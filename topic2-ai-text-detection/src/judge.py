"""基于大模型的检测器。

  judge9b / judge36   LLM 判别：让 Qwen3.5-9B / Qwen3.6-35B-A3B 直接判断“人写还是 AI 写”，输出 0–100 的 AI 概率作为分数（零样本）。
  dna_ngram / dna_embed 重生成比对（DNA-GPT 思路，Yang 等 2023）：已知题目时让同一模型再回答 3 次（温度 1.0），
                       看待测文本与重生成的字符二元组重合度 / 语义相似度；越像“同一个模型会写出来的话”，分数越高。
只对 dev / test 划分的文本打分（train 不需要）。

用法：python -m src.judge --task judge9b | judge36 | dna | all
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from src import config
from src.detectors import embed
from src.generate import build_prompt
from src.llm import run_jobs
from src.texts import OUT, TEXTS
from src.textutil import char_ngrams

ROOT = OUT.parents[1]
SCORES = OUT / "scores"
REGEN = OUT / "dna" / "regen"
# 判别模型：便宜的 Qwen3.5-9B 判全部文本；主模型 Qwen3.6-35B-A3B 输出单价高，只判原始文本（base）。
JUDGES = {"judge9b": config.CHEAP, "judge36": config.MAIN_MODEL}
BASE_ONLY = {"judge36"}
JUDGE_PROMPT = ("请判断下面这段中文回答是由人写的，还是由 AI（大语言模型）生成的。\n\n"
                "只输出一个 0 到 100 的整数，表示“由 AI 生成”的概率百分比；不要输出任何其他内容。\n\n{text}")
REGEN_MODEL, K = config.MAIN_MODEL, 2          # 重生成比对：主模型每题再答 2 次（温度 1.0）
_INT = re.compile(r"\d{1,3}")


def judge_score(record: dict) -> float:
    match = _INT.search(record.get("content") or "")
    return float(match.group()) if match else np.nan


def run_judge(name: str, concurrency: int = 8) -> None:
    texts = pd.read_csv(TEXTS)
    rows = texts[texts.split.isin(["dev", "test"])]
    if name in BASE_ONLY:
        rows = rows[rows.variant == "base"]
    jobs = [{"key": tid.replace(":", "__"), "request": {"messages": [{"role": "user", "content": JUDGE_PROMPT.format(text=plain)}],
                                                         "model": JUDGES[name], "temperature": 0.0, "max_tokens": 8, "enable_thinking": False}}
            for tid, plain in zip(rows.tid, rows.plain)]
    print(f"[{name}] {len(jobs)} texts", flush=True)
    run_jobs(jobs, OUT / "judge" / name, concurrency=concurrency)
    retry = [{"key": j["key"] + "_retry", "request": j["request"]} for j in jobs
             if np.isnan(judge_score(json.loads((OUT / "judge" / name / f"{j['key']}.json").read_text(encoding="utf-8"))))]
    if retry:
        print(f"[{name}] {len(retry)} unparseable answers, retrying", flush=True)
        run_jobs(retry, OUT / "judge" / name, concurrency=concurrency)
    scores = []
    for j in jobs:
        first = json.loads((OUT / "judge" / name / f"{j['key']}.json").read_text(encoding="utf-8"))
        second_path = OUT / "judge" / name / f"{j['key']}_retry.json"
        value = judge_score(first)
        if np.isnan(value) and second_path.exists():
            value = judge_score(json.loads(second_path.read_text(encoding="utf-8")))
        scores.append(value)
    SCORES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tid": rows.tid, "score": np.array(scores) / 100.0}).to_csv(SCORES / f"{name}.csv", index=False, encoding="utf-8")
    print(f"[{name}] scored {len(scores)} rows, {int(np.isnan(scores).sum())} missing")


def run_dna(concurrency: int = 8) -> None:
    pairs = pd.read_csv(ROOT / "data" / "processed" / "hc3_pairs.csv")
    test = pairs[pairs.split.isin(["test", "dev"])]                 # dev 也要打分，用来定阈值
    jobs = []
    for r in test.itertuples():
        for k in range(K):
            jobs.append({"key": f"{r.qid}_k{k}", "request": {"messages": build_prompt(r.question, r.human_len), "model": REGEN_MODEL,
                                                             "temperature": 1.0, "max_tokens": 1500, "enable_thinking": False}})
    print(f"[dna] {len(jobs)} regenerations", flush=True)
    run_jobs(jobs, REGEN, concurrency=concurrency)
    texts = pd.read_csv(TEXTS)
    texts = texts[texts.split.isin(["test", "dev"])]
    regen: dict[str, list[str]] = {}
    for r in test.itertuples():
        samples = []
        for k in range(K):
            path = REGEN / f"{r.qid}_k{k}.json"
            if path.exists():
                rec = json.loads(path.read_text(encoding="utf-8"))
                if rec.get("ok"):
                    samples.append(" ".join((rec.get("content") or "").split()))
        regen[r.qid] = samples
    ngram_scores, embed_scores = [np.nan] * len(texts), [np.nan] * len(texts)
    todo, todo_idx = [], []                                     # 先把需要向量化的文本汇总，一次性调用（避免反复读缓存）
    for i, t in enumerate(texts.itertuples()):
        samples = regen.get(t.qid, [])
        if not samples:
            continue
        grams = set(char_ngrams(t.plain, 2))
        ngram_scores[i] = -float(np.mean([1.0 - len(grams & set(char_ngrams(s, 2))) / max(len(grams), 1) for s in samples]))
        todo_idx.append((i, len(samples)))
        todo.extend([t.plain, *samples])
    if todo:
        vectors = embed(todo)
        pos = 0
        for i, k in todo_idx:
            base_vec, sample_vecs = vectors[pos], vectors[pos + 1:pos + 1 + k]
            pos += 1 + k
            embed_scores[i] = -float(np.mean(1.0 - sample_vecs @ base_vec))
    SCORES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tid": texts.tid, "score": ngram_scores}).to_csv(SCORES / "dna_ngram.csv", index=False, encoding="utf-8")
    pd.DataFrame({"tid": texts.tid, "score": embed_scores}).to_csv(SCORES / "dna_embed.csv", index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM 判别与重生成比对检测器")
    parser.add_argument("--task", default="all", choices=[*JUDGES, "dna", "all"])
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    tasks = [*JUDGES, "dna"] if args.task == "all" else [args.task]
    for task in tasks:
        run_dna(args.concurrency) if task == "dna" else run_judge(task, args.concurrency)


if __name__ == "__main__":
    main()
