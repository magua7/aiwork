"""标注复核（盲审）：对金标准与系统输出不一致的 (JD, 技能) 对逐对重新判定。

第一轮标注之后，把测试集上"金标准有而系统没抽到"或"系统抽到而金标准没有"的技能对
全部列出来（不显示是哪个系统给的），再对照 JD 原文重新判断"这份 JD 是否明确提到了这项技能"：
  Y  明确提到（职责/要求里出现，且是技能含义；"优先/加分"项也算）
  N  没有提到（公司介绍、福利里的词；别的含义；仅凭常识推断）
  B  边界情况，评估时不计分
另外随机抽一部分三方一致的技能对做质检，用来估计"未复核部分"的错误率。

用法：
  python -m src.adjudicate build                 生成 data/annotations/adjudication_sheet.csv
  python -m src.adjudicate show --jd-start 0     按 JD 逐份显示原文和待判定的技能对
  python -m src.adjudicate apply                 读取 data/annotations/decisions/*.txt，写出新的 gold.jsonl
                                                 （第一轮标注备份为 gold_round1.jsonl）
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import GOLD, load_gold, load_systems, to_sets
from src.taxonomy import _compile_alias, load_taxonomy, normalize

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
SHEET = ANN / "adjudication_sheet.csv"
DECISIONS = ANN / "decisions"
ROUND1 = ANN / "gold_round1.jsonl"
AUDIT_RATE = 0.10
AUDIT_SEED = 7
CONTEXT = 24


def _evidence(text: str, skill) -> str:
    """文本里前两处触发词命中的上下文片段。"""
    compiled = [(a, re.compile(_compile_alias(a), re.IGNORECASE)) for a in skill.aliases[:60]]
    compiled += [(p, re.compile(p, re.IGNORECASE)) for p in skill.patterns]
    evidence, heads = [], set()
    for label, pattern in compiled:
        for m in pattern.finditer(text):
            snip = text[max(0, m.start() - CONTEXT):m.end() + CONTEXT]
            if snip[:16] not in heads and len(evidence) < 2:
                heads.add(snip[:16])
                evidence.append(f"[{label}]…{snip}…")
    return " ‖ ".join(evidence)


def build(extra_systems: bool = True) -> None:
    taxonomy = load_taxonomy()
    gold = load_gold()
    ids = sorted(gold)
    meta = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id")
    systems = load_systems()
    preds = {n: to_sets(df) for n, df in systems.items()}
    llm_runs = [n for n in preds if n != "regex" and n != "dev_hints" and n != "dev_nohints"]
    existing = set(pd.read_csv(SHEET, dtype=str).pair_id) if SHEET.exists() and extra_systems else set()
    rows = []
    rng = np.random.default_rng(AUDIT_SEED)
    for jid in ids:
        text = normalize(meta.loc[jid, "text"])
        g = gold[jid]["skills"]
        reg = preds["regex"][jid]["skills"]
        main = preds["qwen27b_hints"][jid]["skills"]
        votes = pd.Series([s for n in llm_runs if jid in preds[n] for s in preds[n][jid]["skills"]]).value_counts()
        extra = set(votes[votes >= 2].index)          # 被两个以上模型运行抽到的技能
        undisputed = g & reg & main
        first_pass = not existing
        audit = (sorted(rng.choice(sorted(undisputed), size=int(round(len(undisputed) * AUDIT_RATE)), replace=False))
                 if undisputed and first_pass else [])
        for s in sorted((g | reg | main | extra) - undisputed):
            skill = taxonomy.by_id.get(s)
            if skill is None:
                continue
            rows.append({"pair_id": f"{jid}:{s}", "jd_id": jid, "title": meta.loc[jid, "title"],
                         "recruit_type": meta.loc[jid, "recruit_type"], "skill": s, "name": skill.name,
                         "category": skill.category, "evidence": _evidence(text, skill), "kind": "disputed"})
        for s in audit:
            skill = taxonomy.by_id[s]
            rows.append({"pair_id": f"{jid}:{s}", "jd_id": jid, "title": meta.loc[jid, "title"],
                         "recruit_type": meta.loc[jid, "recruit_type"], "skill": s, "name": skill.name,
                         "category": skill.category, "evidence": _evidence(text, skill), "kind": "audit"})
    frame = pd.DataFrame(rows)
    if existing:
        frame = frame[~frame.pair_id.isin(existing)]
    sheet = (frame if not existing else pd.concat([pd.read_csv(SHEET, dtype=str), frame])
             ).sort_values(["jd_id", "skill"]).reset_index(drop=True)
    sheet.to_csv(SHEET, index=False, encoding="utf-8")
    print(f"新增 {len(frame)} 行；待复核 {int((sheet.kind == 'disputed').sum())} 对，质检抽检 {int((sheet.kind == 'audit').sum())} 对，共 {len(sheet)} 行")


def show(start: int, size: int, max_chars: int = 15000) -> None:
    sheet = pd.read_csv(SHEET, dtype=str).fillna("")
    meta = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id")
    jds = sorted(sheet.jd_id.unique())
    used = n = 0
    for jid in jds[start:]:
        if n >= size or used > max_chars:
            break
        m = meta.loc[jid]
        text = str(m.text)
        if len(text) > 2400:        # 长 JD 保留开头的职责和结尾的要求，省略中间
            text = text[:1000] + "\n……[中间省略]……\n" + text[-1400:]
        print(f"\n=== {jid} 《{m.title}》[{m.recruit_type}|{m.scope_family}] {len(str(m.text))}字")
        print(text)
        for r in sheet[sheet.jd_id == jid].itertuples():
            print(f"  - {r.skill} {r.name}" + (f" | {r.evidence}" if r.evidence else ""))
        used += len(text) + 400
        n += 1
    print(f"\n[已显示到第 {start + n} / {len(jds)} 份 JD]")


def show_jd(jid: str) -> None:
    meta = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id")
    print(meta.loc[jid, "title"]); print(meta.loc[jid, "text"])


def apply(force: bool = False) -> None:
    gold = load_gold()
    labels, notes = {}, {}
    for path in sorted(DECISIONS.glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split(None, 2)
            labels[parts[0].rstrip(":：")] = parts[1].upper()
            notes[parts[0]] = parts[2] if len(parts) > 2 else ""
    sheet = pd.read_csv(SHEET, dtype=str)
    missing = [p for p in sheet.pair_id if p not in labels]
    if missing and not force:
        print(f"还有 {len(missing)} 对没有判定，例如 {missing[:10]}")
        return
    if not ROUND1.exists():
        shutil.copy(GOLD, ROUND1)
    round1 = {json.loads(l)["jd_id"]: set(json.loads(l)["skills"]) for l in ROUND1.read_text(encoding="utf-8").splitlines() if l.strip()}
    changed = {"added": [], "removed": [], "borderline": []}
    for jid, row in gold.items():
        first = round1[jid]
        decided = {pid.split(":")[1]: lab for pid, lab in labels.items() if pid.startswith(jid + ":")}
        final = {s for s, lab in decided.items() if lab == "Y"} | (first - set(decided))   # 没复核的保持第一轮标注
        border = {s for s, lab in decided.items() if lab == "B"}
        changed["added"] += [f"{jid}:{s}" for s in sorted(final - first)]
        changed["removed"] += [f"{jid}:{s}" for s in sorted(first - final - border)]
        changed["borderline"] += [f"{jid}:{s}" for s in sorted(border)]
        row["skills"], row["borderline"] = sorted(final), sorted(border)
    (ANN / "adjudication_notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")
    (ANN / "adjudication_log.json").write_text(json.dumps(changed, ensure_ascii=False, indent=1), encoding="utf-8")
    with GOLD.open("w", encoding="utf-8") as f:
        for jid in sorted(gold):
            f.write(json.dumps(gold[jid], ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in changed.items()}, "borderline:", sum(len(r["borderline"]) for r in gold.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="标注复核")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("show"); s.add_argument("--jd-start", dest="start", type=int, default=0); s.add_argument("--size", type=int, default=20)
    j = sub.add_parser("jd"); j.add_argument("jd_id")
    a = sub.add_parser("apply"); a.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.cmd == "build":
        build()
    elif args.cmd == "show":
        show(args.start, args.size)
    elif args.cmd == "jd":
        show_jd(args.jd_id)
    else:
        apply(args.force)
