"""误差分析：列出正则基线和主实验在测试集上的每个 FP / FN，并给每条错误归类。

评估前，金标准已经过一轮盲审复核（src/adjudicate.py），复核时每对都写了一句理由
（data/annotations/adjudication_notes.json）。这里把理由归并为报告里的误差类别：
  漏抽（FN）——大模型：通用素质类 / 证书类 / 加分项 / 仅出现在职责里 / 要求中的显式技能 / 无触发词的隐含表述
              正则：  触发词未覆盖（再按技能大类细分）
  误抽（FP）——按复核理由归并：公司或团队介绍、描述对象或目标处的词、按岗位名称推断、
              词面歧义、运维故障应急、认证未指明、团队或产品名、其他
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.evaluate import drop_borderline, load_gold, load_systems, to_sets
from src.extract_llm import MAX_JD_CHARS
from src.taxonomy import load_taxonomy, normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
NOTES = ROOT / "data" / "annotations" / "adjudication_notes.json"
CONTEXT = 28
HEADER = re.compile(r"任职要求|岗位要求|职位要求|任职资格|我们希望你|我们期望你|加分项|preferred|"
                    r"requirements?|qualifications?|must have|what we look for")
BONUS_HEADER = re.compile(r"加分项|preferred")
FP_RULES = [
    (r"公司|团队介绍|福利|亮点|简介", "公司或团队介绍里的词"),
    (r"岗位名", "按岗位名称推断"),
    (r"非安全事件|故障应急|硬件应急|网络运营应急|基础设施应急", "运维故障应急≠安全事件"),
    (r"误匹配|会议名|芯片|为威胁|为业务场景|团队名|为产品名|公司名|雇主", "词面歧义或团队/产品名"),
    (r"无依据|无明确|未提|未点名|未指明|仅Windows", "无词面依据的推断"),
]
FP_DEFAULT = "一词多义或语境不符"


def section_of(text: str, pos: int) -> str:
    headers = list(HEADER.finditer(text, 0, pos))
    if not headers:
        return "duties"
    return "bonus" if BONUS_HEADER.search(headers[-1].group(0)) else "requirements"


def fp_category(note: str, category: str) -> str:
    if category == "cert":
        return "认证未指明具体门类"
    for pattern, label in FP_RULES:
        if re.search(pattern, note):
            return label
    return FP_DEFAULT


def fn_category(skill, text: str, pos: int | None, near_bonus: bool, kind: str) -> str:
    if kind == "regex":       # 正则只认触发词，漏抽一律是词表没覆盖这种写法
        return "触发词未覆盖：" + ("通用素质类" if skill.category == "soft" else
                                   "证书类" if skill.category == "cert" else "其他技能表述")
    if skill.category == "soft":
        return "通用素质类技能"
    if skill.category == "cert":
        return "证书类"
    if pos is None:
        return "无触发词的隐含表述"
    if near_bonus or section_of(text, pos) == "bonus":
        return "加分项或优先条件"
    return "仅出现在岗位职责中" if section_of(text, pos) == "duties" else "任职要求中的显式技能"


def build_cases(systems: dict[str, pd.DataFrame], main: str) -> pd.DataFrame:
    taxonomy = load_taxonomy()
    gold = load_gold()
    notes = json.loads(NOTES.read_text(encoding="utf-8")) if NOTES.exists() else {}
    ids = sorted(gold)
    meta = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id")
    preds = drop_borderline(gold, {n: to_sets(df) for n, df in systems.items()})
    covering = [n for n, p in preds.items() if all(j in p for j in ids)]
    rows = []
    for system in ["regex", main]:
        kind = "regex" if system == "regex" else "llm"
        for jid in ids:
            g, p = set(gold[jid]["skills"]), preds[system][jid]["skills"]
            text = normalize(meta.loc[jid, "text"])
            truncated = len(str(meta.loc[jid, "text"])) > MAX_JD_CHARS
            for skill, err in [(s, "FN") for s in sorted(g - p)] + [(s, "FP") for s in sorted(p - g)]:
                info = taxonomy.by_id[skill]
                ev = info.find_evidence(text)
                alias, pos, snippet = "", None, ""
                if ev:
                    alias, a, b = ev
                    pos, snippet = a, text[max(0, a - CONTEXT):b + CONTEXT]
                near_bonus = any(w in snippet for w in ("优先", "加分", "尤佳", "更好"))
                key = f"{jid}:{skill}"
                note = notes.get(key, "")
                category = (fn_category(info, text, pos, near_bonus, kind) if err == "FN"
                            else fp_category(note, info.category))
                rows.append({
                    "system": system, "error_type": err, "jd_id": jid, "title": meta.loc[jid, "title"],
                    "recruit_type": meta.loc[jid, "recruit_type"], "scope_family": meta.loc[jid, "scope_family"],
                    "skill": skill, "name": info.name, "skill_category": info.category,
                    "category": category, "evidence": alias, "snippet": snippet, "review_note": note,
                    "near_bonus": near_bonus, "truncated": truncated,
                    "n_systems_predict": sum(skill in preds[n][jid]["skills"] for n in covering), "n_systems": len(covering),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成误差案例清单并按原因归类")
    parser.add_argument("--main", default="qwen27b_hints")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = build_cases(load_systems(), args.main)
    cases.to_csv(OUT / "error_cases.csv", index=False, encoding="utf-8")

    summary = (cases.groupby(["system", "error_type", "category"]).size().rename("n").reset_index()
               .assign(share=lambda d: d.n / d.groupby(["system", "error_type"]).n.transform("sum"))
               .sort_values(["system", "error_type", "n"], ascending=[True, True, False]))
    summary.to_csv(OUT / "error_summary.csv", index=False, encoding="utf-8")

    conf = pd.read_csv(OUT / "confusion_matrices.csv")
    long = conf.melt(id_vars=["system", "field", "gold"], var_name="predicted", value_name="n")
    off = long[(long.gold != long.predicted) & (long.n > 0) & long.system.isin(["regex", args.main])]
    off.to_csv(OUT / "classification_errors.csv", index=False, encoding="utf-8")

    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    print(summary.round(3).to_string(index=False))
    print(f"\n共 {len(cases)} 条误差案例；JD 被截断的案例 {int(cases.truncated.sum())} 条")
    print("\n分类字段错误：\n", off.to_string(index=False))


if __name__ == "__main__":
    main()
