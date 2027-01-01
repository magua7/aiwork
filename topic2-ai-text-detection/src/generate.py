"""生成 AI 文本样本：对 HC3 的每道题，让开源模型写一条回答，与人类回答配对。

设计要点见 docs/plan.md：
  * 篇幅对齐同一题的人类回答（四舍五入到 50 字），避免“AI 文本更长”这类混杂因素；
  * 温度 0.7，直接输出回答正文；截断、过短、自称 AI 的输出重新生成一次，仍不合格则作废；
  * 每个请求的原始返回落盘（data/outputs/gen/<生成器>/<题号>[_retry].json），可断点续跑，也能离线复现。

用法：python -m src.generate --generator all            # 全部生成器
      python -m src.generate --generator qwen9b         # 只跑主生成器
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from src import config, data_hc3
from src.llm import run_jobs

ROOT = data_hc3.ROOT
OUT = ROOT / "data" / "outputs"
GEN_DIR = OUT / "gen"
ANSWERS = OUT / "ai_answers.csv"

SYSTEM = "你是一名中文问答网站的资深答题者，回答准确、具体、语言自然。"
USER_TMPL = "{question}\n\n请用中文作答，篇幅约 {n} 字。直接写出回答正文，不要复述问题，也不要提到自己是 AI 或语言模型。"

# thinking=False：请求里带 enable_thinking=false；None：不带该字段（非 Qwen3 系模型）
# qwen9b 是之前用 Qwen3.5-9B 生成的样本（账户余额用尽前写了 647 条），这里不再生成，只整理已有结果，用作“另一个生成器”。
GENERATORS = {
    "qwen36": {"model": config.MAIN_MODEL, "thinking": False, "splits": ("train", "dev", "test"), "max_tokens": 1500},
    "qwen9b": {"model": config.CHEAP, "thinking": False, "splits": (), "max_tokens": 1500},
    "glmz1": {"model": config.FREE, "thinking": None, "splits": ("test",), "max_tokens": 6000},
}
MAIN = config.MAIN
SELF_REFERENCE = re.compile(r"作为(?:一个|一名|一种)?(?:AI|人工智能|语言模型|助手|机器人|大模型)|"
                            r"我是(?:一个|一名|一种)?(?:AI|人工智能|语言模型|机器人|助手|大模型)|"
                            r"(?:AI|人工智能)(?:助手|模型)|本人(?:是|作为)")


def target_len(human_len: int) -> int:
    return max(100, int(round(human_len / 50.0)) * 50)


def build_prompt(question: str, human_len: int) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TMPL.format(question=question, n=target_len(human_len))}]


def is_valid(record: dict) -> bool:
    text = " ".join((record.get("content") or "").split())
    return bool(record.get("ok")) and record.get("finish_reason") == "stop" and len(text) >= 80 and not SELF_REFERENCE.search(text)


def collect(pairs: pd.DataFrame, generator: str) -> pd.DataFrame:
    rows = []
    for r in pairs.itertuples():
        attempts = [GEN_DIR / generator / f"{r.qid}{suffix}.json" for suffix in ("", "_retry")]
        attempts = [p for p in attempts if p.exists()]
        if not attempts:
            continue
        records = [json.loads(p.read_text(encoding="utf-8")) for p in attempts]
        good = next((rec for rec in records if is_valid(rec)), None)
        final = good or records[-1]
        first = records[0]
        rows.append({"qid": r.qid, "generator": generator, "model": final.get("model"), "split": r.split, "domain": r.domain,
                     "text": (final.get("content") or "").strip(), "ok": good is not None,     # 保留换行，格式痕迹分析要用
                     "finish_reason": final.get("finish_reason"), "attempt": len(attempts),
                     "prompt_tokens": sum(rec.get("prompt_tokens") or 0 for rec in records),
                     "completion_tokens": sum(rec.get("completion_tokens") or 0 for rec in records),
                     "latency_s": first.get("latency_s")})
    return pd.DataFrame(rows)


def run(generator: str, pairs: pd.DataFrame | None = None, concurrency: int = 4) -> pd.DataFrame:
    spec = GENERATORS[generator]
    if pairs is None:
        pairs = pd.read_csv(data_hc3.OUT)
    pairs = pairs[pairs.split.isin(spec["splits"])]
    jobs = []
    for r in pairs.itertuples():
        request = {"messages": build_prompt(r.question, r.human_len), "model": spec["model"], "temperature": 0.7,
                   "enable_thinking": spec["thinking"], "max_tokens": spec["max_tokens"]}
        jobs.append({"key": r.qid, "request": request})
    print(f"[{generator}] {spec['model']}: {len(jobs)} questions on {', '.join(spec['splits'])}")
    run_jobs(jobs, GEN_DIR / generator, concurrency=concurrency)
    # 第一次输出不合格的题再试一次
    retry = [job for job in jobs if not is_valid(json.loads((GEN_DIR / generator / f"{job['key']}.json").read_text(encoding="utf-8")))]
    for job in retry:
        job["key"] += "_retry"
    if retry:
        print(f"[{generator}] retrying {len(retry)} invalid answers")
        run_jobs(retry, GEN_DIR / generator, concurrency=concurrency)
    return collect(pairs, generator)


def usage_table() -> pd.DataFrame:
    rows = {}
    for path in sorted(GEN_DIR.glob("*/*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        row = rows.setdefault(rec.get("model"), {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
        row["requests"] += 1
        row["prompt_tokens"] += rec.get("prompt_tokens") or 0
        row["completion_tokens"] += rec.get("completion_tokens") or 0
    table = pd.DataFrame([{"model": m, **v} for m, v in rows.items()])
    return table.sort_values("model").reset_index(drop=True) if len(table) else table


def main() -> None:
    parser = argparse.ArgumentParser(description="用开源模型生成 AI 文本样本")
    parser.add_argument("--generator", default="all", choices=[*GENERATORS, "all"])
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--collect-only", action="store_true", help="不调用模型，只从已有原始返回整理表格")
    parser.add_argument("--limit", type=int, default=0, help="只处理每个集合的前 N 道题（试跑用，原始返回会被正式运行复用）")
    args = parser.parse_args()
    names = list(GENERATORS) if args.generator == "all" else [args.generator]
    pairs = pd.read_csv(data_hc3.OUT)
    if args.limit:
        keep = pairs.groupby("split").head(args.limit).qid
        pairs = pairs[pairs.qid.isin(keep)]
    frames = []
    for name in names:
        if not args.collect_only:
            run(name, pairs, args.concurrency)
        frames.append(collect(pairs, name))
    answers = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    answers.to_csv(ANSWERS, index=False, encoding="utf-8")
    usage = usage_table()
    usage.to_csv(OUT / "usage_gen.csv", index=False, encoding="utf-8")
    print(usage.to_string(index=False))
    print(answers.groupby(["generator", "split"]).ok.agg(["size", "sum"]).to_string())
    length = answers[answers.ok].assign(n=lambda d: d.text.str.len()).groupby("generator").n.describe()[["count", "mean", "50%"]]
    print("answer length (chars):\n" + length.round(0).to_string())


if __name__ == "__main__":
    main()
