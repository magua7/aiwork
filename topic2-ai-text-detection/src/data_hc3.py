"""测试样本来源：HC3 中文版（Hello-SimpleAI/HC3-Chinese）。

HC3（Human ChatGPT Comparison Corpus）对同一个问题同时收集了人类回答和 ChatGPT 的回答，
所以可以做成“同一道题、人写一份、模型写一份”的配对设计，把题目内容这个混杂因素控制住。
本模块负责：下载数据（约 21.7 MB，经 hf-mirror 镜像）、解析、筛选、划分 train / dev / test，并记录来源与校验值。

用法：python -m src.data_hc3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.llm import UA

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "hc3_chinese_all.jsonl"
MANIFEST = ROOT / "data" / "raw" / "hc3_source.json"
OUT = ROOT / "data" / "processed" / "hc3_pairs.csv"
URL = "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/all.jsonl"
README_URL = "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/README.md"
MIN_LEN, MAX_LEN = 150, 600          # 人类回答的字数范围；太短没有风格信息，太长生成成本高
# 按领域分层：test 用于最终评估，dev 用于定阈值和调参，train 用于训练监督检测器；
# 其余题目归入 pool，只使用它们的人类回答（训练自训练语言模型），不调用模型生成，节省接口费用。
# 同一随机种子下每个领域的打乱顺序固定，所以缩小规模时新划分是旧划分的前缀，已有样本可以原样复用。
SPLIT_SIZES = {"test": 220, "dev": 120, "train": 400}
SEED = 42


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(force: bool = False) -> dict:
    """下载数据文件和 README（记录许可证）。已经下载过且校验值一致时不再下载。"""
    if RAW.exists() and MANIFEST.exists() and not force:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if manifest.get("sha256") == sha256_of(RAW):
            return manifest
    RAW.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with requests.get(URL, headers={"User-Agent": UA}, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(RAW, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
    readme = requests.get(README_URL, headers={"User-Agent": UA}, timeout=60)
    (RAW.parent / "hc3_README.md").write_text(readme.text, encoding="utf-8")
    manifest = {"dataset": "Hello-SimpleAI/HC3-Chinese", "file": "all.jsonl", "url": URL,
                "bytes": RAW.stat().st_size, "sha256": sha256_of(RAW),
                "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "seconds": round(time.time() - started, 1)}
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load() -> pd.DataFrame:
    rows = []
    with open(RAW, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append({"row_id": i, "question": (obj.get("question") or "").strip(), "source": obj.get("source", ""),
                         "human": obj.get("human_answers") or [], "chatgpt": obj.get("chatgpt_answers") or []})
    return pd.DataFrame(rows)


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def pick(answers: list[str], lo: int = MIN_LEN, hi: int = MAX_LEN) -> str | None:
    """取第一条字数合适的回答；都不合适时返回 None。"""
    for a in answers:
        a = _clean(a)
        if lo <= len(a) <= hi:
            return a
    return None


def build(seed: int = SEED) -> pd.DataFrame:
    """每个问题取一条字数合适的人类回答；没有合适应答的问题不进入实验。按领域分层划分数据集。"""
    df = load()
    rows = []
    for r in df.itertuples():
        human = pick(r.human)
        if human is None or len(r.question) < 6:
            continue
        chatgpt = pick(r.chatgpt, lo=0, hi=MAX_LEN * 2)
        rows.append({"question": r.question, "domain": r.source, "human": human, "hc3_chatgpt": chatgpt or ""})
    pairs = pd.DataFrame(rows).drop_duplicates("question").reset_index(drop=True)
    rng = random.Random(seed)
    pairs["split"] = "pool"
    for domain, group in pairs.groupby("domain"):
        index = list(group.index)
        rng.shuffle(index)
        n_test = round(len(index) * SPLIT_SIZES["test"] / len(pairs))      # 各领域按占比分配测试集、开发集和训练集
        n_dev = round(len(index) * SPLIT_SIZES["dev"] / len(pairs))
        n_train = round(len(index) * SPLIT_SIZES["train"] / len(pairs))
        pairs.loc[index[:n_test], "split"] = "test"
        pairs.loc[index[n_test:n_test + n_dev], "split"] = "dev"
        pairs.loc[index[n_test + n_dev:n_test + n_dev + n_train], "split"] = "train"
    pairs.insert(0, "qid", [f"Q{i:05d}" for i in range(1, len(pairs) + 1)])
    pairs = pairs.sample(frac=1, random_state=seed).reset_index(drop=True)      # 打乱，避免文件顺序泄露领域
    pairs["human_len"] = pairs.human.str.len()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(OUT, index=False, encoding="utf-8")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并整理 HC3 中文配对语料")
    parser.add_argument("--force", action="store_true", help="重新下载")
    args = parser.parse_args()
    manifest = fetch(args.force)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    pairs = build()
    print(len(pairs), "questions with a usable human answer")
    print(pandas_table(pairs))


def pandas_table(pairs: pd.DataFrame) -> str:
    table = pairs.pivot_table(index="domain", columns="split", values="qid", aggfunc="count", fill_value=0)
    table["total"] = table.sum(axis=1)
    table["human_len_median"] = pairs.groupby("domain").human_len.median()
    return table.to_string()


if __name__ == "__main__":
    main()
