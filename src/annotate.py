"""标注辅助工具：分批展示待标注 JD、校验金标准文件。

用法：
  python -m src.annotate show --batch 0 --size 12     # 显示第 0 批（12 条）JD 原文
  python -m src.annotate validate                     # 校验 data/annotations/gold.jsonl

金标准文件 data/annotations/gold.jsonl 每行一个 JSON：
  {"jd_id": "JD0001", "role": "安全运营服务", "education": "本科", "exp_class": "1-3年",
   "skills": ["linux", "sec_ops"], "note": "可选备注"}
标注规范见 docs/annotation_guidelines.md。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.extract_llm import EDU_CLASSES, EXP_CLASSES, ROLES
from src.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "annotations"
GOLD = ANN_DIR / "gold.jsonl"
MAX_CHARS = 1800


def load_set(split: str | None = None) -> pd.DataFrame:
    ann = pd.read_csv(ANN_DIR / "annotation_set.csv")
    if split:
        ann = ann[ann["split"] == split]
    df = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id")
    return df.loc[ann.jd_id].reset_index()


def show(batch: int, size: int, split: str) -> None:
    df = load_set(split)
    chunk = df.iloc[batch * size:(batch + 1) * size]
    for _, r in chunk.iterrows():
        text = r.text if len(r.text) <= MAX_CHARS else r.text[:MAX_CHARS] + f" …[截断，共 {len(r.text)} 字]"
        print(f"\n#### {r.jd_id} | {r.title} | {r.recruit_type} | {r.source}")
        print(text.replace("\n", " ⏎ "))


def validate() -> None:
    taxonomy = load_taxonomy()
    valid = {"role": ROLES, "education": EDU_CLASSES, "exp_class": EXP_CLASSES}
    rows = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["jd_id"] for r in rows]
    problems = []
    if len(ids) != len(set(ids)):
        problems.append("存在重复的 jd_id")
    for r in rows:
        for field, allowed in valid.items():
            if r.get(field) not in allowed:
                problems.append(f"{r['jd_id']} {field}={r.get(field)!r} 不在选项内")
        bad = [s for s in r.get("skills", []) if s not in taxonomy.by_id]
        if bad:
            problems.append(f"{r['jd_id']} 词表外技能 {bad}")
        if len(set(r.get("skills", []))) != len(r.get("skills", [])):
            problems.append(f"{r['jd_id']} 技能重复")
    test_ids = set(load_set("test").jd_id)
    print(f"已标注 {len(rows)} 条；测试集共 {len(test_ids)} 条，已覆盖 {len(test_ids & set(ids))} 条；"
          f"开发集已标 {len(set(ids) & set(load_set('dev').jd_id))} 条")
    print("问题：", problems if problems else "无")


def main() -> None:
    parser = argparse.ArgumentParser(description="标注辅助工具")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_show = sub.add_parser("show", help="显示一批待标注 JD")
    p_show.add_argument("--batch", type=int, default=0)
    p_show.add_argument("--size", type=int, default=12)
    p_show.add_argument("--split", default="test", choices=["test", "dev"])
    sub.add_parser("validate", help="校验金标准文件")
    args = parser.parse_args()
    if args.cmd == "show":
        show(args.batch, args.size, args.split)
    else:
        validate()


if __name__ == "__main__":
    main()
