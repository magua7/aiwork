"""评估：在人工标注集上计算技能抽取与三项分类字段的指标，并把各系统与正则基线对比。

参与的系统（都在 data/outputs 下）：
  regex_pred.csv            正则基线
  llm_pred_<tag>.csv        各次大模型运行（主实验、对照，以及规则召回 + 模型逐项判定的混合抽取）

技能抽取按 (JD, 技能) 对计算 TP/FP/FN：微平均 P/R/F1、按技能的宏平均 F1、
精确集合命中率，并给出按 JD 重采样的 Bootstrap 95% 置信区间；
系统之间的差异用配对 Bootstrap 和 McNemar 检验。
每个系统相对正则基线“保留 / 剔除 / 新增”了多少技能对，写入 decision_flow.csv。
分类字段（岗位类别、学历、经验）报告准确率和宏平均 F1，并保存混淆矩阵。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "annotations" / "gold.jsonl"
OUT = ROOT / "data" / "outputs"
FIELDS = ["role", "education", "exp_class"]
BOOTSTRAP_N = 1000
SEED = 0


def load_gold() -> dict[str, dict]:
    rows = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = {r["jd_id"]: r for r in rows}
    for r in gold.values():
        r["skills"] = set(r["skills"])
    return gold


def drop_borderline(gold: dict, preds: dict[str, dict]) -> dict[str, dict]:
    """复核时标为"边界"的 (JD, 技能) 对不计分：从金标准和各系统预测里同时去掉。"""
    for jid, row in gold.items():
        row["skills"] -= set(row.get("borderline", []))
    for pred in preds.values():
        for jid, row in pred.items():
            if jid in gold:
                row["skills"] -= set(gold[jid].get("borderline", []))
    return preds


def load_systems() -> dict[str, pd.DataFrame]:
    systems = {"regex": pd.read_csv(OUT / "regex_pred.csv")}
    for path in sorted(OUT.glob("llm_pred_*.csv")):
        systems[path.stem.replace("llm_pred_", "")] = pd.read_csv(path)
    return systems


def split_skills(value) -> set[str]:
    return {s for s in str(value if isinstance(value, str) else "").split(";") if s}


def to_sets(pred: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for r in pred.itertuples():
        out[r.jd_id] = {"skills": split_skills(r.skills), "role": r.role, "education": r.education,
                        "exp_class": r.exp_class, "parse_ok": getattr(r, "parse_ok", True)}
    return out


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def skill_counts(gold: dict, pred: dict, ids: list[str], keep=None) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for jid in ids:
        g, p = gold[jid]["skills"], pred[jid]["skills"]
        if keep:
            g, p = {s for s in g if keep(s)}, {s for s in p if keep(s)}
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    return tp, fp, fn


def skill_metrics(gold: dict, pred: dict, ids: list[str], taxonomy) -> tuple[dict, pd.DataFrame]:
    per = defaultdict(lambda: [0, 0, 0])          # 技能 -> [TP, 预测数, 金标准数]
    exact, jac = 0, []
    for jid in ids:
        g, p = set(gold[jid]["skills"]), pred[jid]["skills"]
        for s in g & p:
            per[s][0] += 1
        for s in p:
            per[s][1] += 1
        for s in g:
            per[s][2] += 1
        exact += g == p
        jac.append(len(g & p) / len(g | p) if g | p else 1.0)
    rows = []
    for sid, (tp, npred, ngold) in per.items():
        rows.append({"skill": sid, "name": taxonomy.by_id[sid].name if sid in taxonomy.by_id else sid,
                     "category": taxonomy.by_id[sid].category if sid in taxonomy.by_id else "?",
                     "tp": tp, "pred_n": npred, "gold_n": ngold, **_prf(tp, npred - tp, ngold - tp)})
    table = pd.DataFrame(rows).sort_values(["gold_n", "f1"], ascending=False)
    tp, fp, fn = skill_counts(gold, pred, ids)
    tech = set(taxonomy.technical_ids())
    ttp, tfp, tfn = skill_counts(gold, pred, ids, keep=lambda s: s in tech)
    seen = table[table.gold_n > 0]
    return {
        "skill_pairs_gold": int((table.gold_n).sum()), "skill_pairs_pred": int(table.pred_n.sum()),
        "tp": tp, "fp": fp, "fn": fn, **_prf(tp, fp, fn),
        "macro_f1": float(seen.f1.mean()) if len(seen) else 0.0,
        "tech_precision": _prf(ttp, tfp, tfn)["precision"], "tech_recall": _prf(ttp, tfp, tfn)["recall"],
        "tech_f1": _prf(ttp, tfp, tfn)["f1"],
        "exact_set_match": exact / len(ids), "mean_jaccard": float(np.mean(jac)),
        "skills_per_jd_pred": float(np.mean([len(pred[j]["skills"]) for j in ids])),
        "skills_per_jd_gold": float(np.mean([len(gold[j]["skills"]) for j in ids])),
    }, table


def bootstrap(gold: dict, preds: dict[str, dict], ids: list[str], reference: str = "regex") -> pd.DataFrame:
    """按 JD 重采样：给出每个系统 P/R/F1 的置信区间，以及各系统相对参照系统的 F1 差值区间。"""
    rng = np.random.default_rng(SEED)
    names = list(preds)
    samples = {n: [] for n in names}
    diffs = {n: [] for n in names if n != reference}
    for _ in range(BOOTSTRAP_N):
        resampled = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
        f1s = {}
        for n in names:
            tp, fp, fn = skill_counts(gold, preds[n], resampled)
            m = _prf(tp, fp, fn)
            samples[n].append((m["precision"], m["recall"], m["f1"]))
            f1s[n] = m["f1"]
        for n in diffs:
            diffs[n].append(f1s[n] - f1s[reference])
    rows = []
    for n in names:
        arr = np.array(samples[n])
        row = {"system": n}
        for k, label in enumerate(["precision", "recall", "f1"]):
            lo, hi = np.percentile(arr[:, k], [2.5, 97.5])
            row.update({f"{label}_lo": lo, f"{label}_hi": hi})
        if n in diffs:
            lo, hi = np.percentile(diffs[n], [2.5, 97.5])
            row.update({"f1_diff_mean": float(np.mean(diffs[n])), "f1_diff_lo": lo, "f1_diff_hi": hi,
                        "f1_diff_gt0_share": float(np.mean(np.array(diffs[n]) > 0))})
        rows.append(row)
    return pd.DataFrame(rows)


def mcnemar(gold: dict, pred_a: dict, pred_b: dict, ids: list[str]) -> dict:
    """对每个 (JD, 技能) 对比较两个系统谁对谁错；b = A对B错，c = A错B对。"""
    b = c = 0
    for jid in ids:
        g, pa, pb = gold[jid]["skills"], pred_a[jid]["skills"], pred_b[jid]["skills"]
        for s in g | pa | pb:
            ra, rb = (s in pa) == (s in g), (s in pb) == (s in g)
            if ra and not rb:
                b += 1
            elif rb and not ra:
                c += 1
    p_value = min(1.0, 2 * binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p_value}


def classification_metrics(gold: dict, pred: dict, ids: list[str], system: str) -> tuple[dict, list[pd.DataFrame]]:
    out, tables = {}, []
    for field in FIELDS:
        y_true = [gold[j][field] for j in ids]
        y_pred = [pred[j][field] for j in ids]
        labels = sorted(set(y_true) | {p for p in y_pred if isinstance(p, str)})
        acc = accuracy_score(y_true, y_pred)
        valid = [p if isinstance(p, str) else "(空)" for p in y_pred]
        out[f"{field}_acc"] = acc
        out[f"{field}_macro_f1"] = f1_score(y_true, valid, labels=labels, average="macro", zero_division=0)
        cm = pd.DataFrame(confusion_matrix(y_true, valid, labels=labels), index=labels, columns=labels)
        tables.append(cm.rename_axis(index="gold", columns="predicted").reset_index()
                      .assign(system=system, field=field))
    return out, tables


def stratified_skills(gold: dict, pred: dict, meta: pd.DataFrame, ids: list[str], system: str) -> list[dict]:
    rows = []
    for dim in ("source", "recruit_type", "scope_family"):
        for value, group in meta[meta.index.isin(ids)].groupby(dim):
            gids = [j for j in ids if j in set(group.index)]
            tp, fp, fn = skill_counts(gold, pred, gids)
            rows.append({"system": system, "dimension": dim, "value": value, "n_jds": len(gids), **_prf(tp, fp, fn)})
    return rows


def decision_flow(gold: dict, pred: dict, regex: dict, ids: list[str]) -> dict[str, int]:
    """相对正则基线，一个系统“保留 / 剔除 / 新增”了多少（JD，技能）对，各自对错如何。"""
    kept_tp = drop_tp = kept_fp = drop_fp = extra_tp = extra_fp = 0
    for jid in ids:
        g, p, r = gold[jid]["skills"], pred[jid]["skills"], regex[jid]["skills"]
        kept_tp += len(g & r & p)
        drop_tp += len((g & r) - p)
        kept_fp += len((r - g) & p)
        drop_fp += len(r - g - p)
        extra_tp += len((g & p) - r)
        extra_fp += len((p - g) - r)
    return {"regex_tp_kept": kept_tp, "regex_tp_dropped": drop_tp, "regex_fp_kept": kept_fp, "regex_fp_removed": drop_fp,
            "extra_tp": extra_tp, "extra_fp": extra_fp}


def main() -> None:
    parser = argparse.ArgumentParser(description="在标注集上评估各系统")
    parser.add_argument("--main", default="qwen27b_hints", help="主实验的运行标签")
    args = parser.parse_args()
    taxonomy = load_taxonomy()
    gold = load_gold()
    ids = sorted(gold)
    meta = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id")
    systems = load_systems()
    preds = {name: to_sets(df) for name, df in systems.items()}
    preds = {n: p for n, p in preds.items() if all(j in p for j in ids)}   # 只评估覆盖了整个测试集的系统
    drop_borderline(gold, preds)
    if args.main in preds and "regex" in preds:        # 两个混合系统：正则 ∪ 模型、正则 ∩ 模型
        for name, op in (("hybrid_union", set.union), ("hybrid_intersect", set.intersection)):
            systems[name] = systems[args.main]
            preds[name] = {j: {**preds[args.main][j],
                               "skills": op(preds[args.main][j]["skills"], preds["regex"][j]["skills"])} for j in ids}

    summary, per_skill, confusions, strata, decision_flows = [], [], [], [], []
    for name, pred in preds.items():
        metrics, table = skill_metrics(gold, pred, ids, taxonomy)
        cls, cm_tables = classification_metrics(gold, pred, ids, name)
        df = systems[name]
        sub = df[df.jd_id.isin(ids)]
        decision_flows.append({"system": name, **decision_flow(gold, pred, preds["regex"], ids)})

        def col(c):                                    # 大模型输出独有的列，正则基线没有
            return sub[c] if c in sub.columns else None

        parse_col, invalid_col = col("parse_ok"), col("invalid_skills")
        parse_ok_flags = parse_col.astype(str).str.lower().eq("true") if parse_col is not None else None
        summary.append({"system": name, "n_jds": len(ids), **metrics, **cls,
                        "parse_ok_rate": float(parse_ok_flags.mean()) if parse_ok_flags is not None else 1.0,
                        "jds_parse_failed": int((~parse_ok_flags).sum()) if parse_ok_flags is not None else 0,
                        "invalid_skill_mentions": int(invalid_col.fillna("").map(lambda v: len([x for x in str(v).split(";") if x])).sum())
                        if invalid_col is not None else 0,
                        "latency_s_mean": float(col("latency_s").mean()) if col("latency_s") is not None else np.nan,
                        "prompt_tokens_total": float(col("prompt_tokens").fillna(0).sum()) if col("prompt_tokens") is not None else np.nan,
                        "completion_tokens_total": float(col("completion_tokens").fillna(0).sum()) if col("completion_tokens") is not None else np.nan,
                        "reasoning_tokens_total": float(col("reasoning_tokens").fillna(0).sum()) if col("reasoning_tokens") is not None else np.nan})
        per_skill.append(table.assign(system=name))
        confusions.extend(cm_tables)
        strata.extend(stratified_skills(gold, pred, meta, ids, name))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUT / "metrics_summary.csv", index=False, encoding="utf-8")
    pd.concat(per_skill).to_csv(OUT / "per_skill_metrics.csv", index=False, encoding="utf-8")
    pd.concat(confusions).to_csv(OUT / "confusion_matrices.csv", index=False, encoding="utf-8")
    pd.DataFrame(strata).to_csv(OUT / "metrics_by_stratum.csv", index=False, encoding="utf-8")
    pd.DataFrame([row for row in decision_flows if row["system"] in preds]).to_csv(
        OUT / "decision_flow.csv", index=False, encoding="utf-8")

    # 主实验与各对照都和正则基线配对比较；思考模式等只覆盖子集的系统单独比较
    ci = bootstrap(gold, preds, ids)
    ci.to_csv(OUT / "metrics_bootstrap_ci.csv", index=False, encoding="utf-8")
    tests = []
    main_pred = preds[args.main]
    for name, pred in preds.items():
        if name == args.main:
            continue
        res = mcnemar(gold, main_pred, pred, ids)
        tests.append({"system_a": args.main, "system_b": name, **res,
                      "significant_0.05": res["p_value"] < 0.05})
    for name in ("hybrid9b", "hybrid9b_keeponly", "hybrid27b"):        # 规则召回 + 逐项判定的系统直接和正则基线配对
        if name in preds:
            res = mcnemar(gold, preds[name], preds["regex"], ids)
            tests.append({"system_a": name, "system_b": "regex", **res, "significant_0.05": res["p_value"] < 0.05})
    # 只覆盖部分测试集的运行（如思考模式）：在它的子集上与主实验比较
    subset_runs = drop_borderline(gold, {n: to_sets(df) for n, df in systems.items()
                                          if not all(j in to_sets(df) for j in ids)})
    subset_rows = []
    for name, pred in subset_runs.items():
        sub = [j for j in ids if j in pred]
        if len(sub) < 10:
            continue
        parsed = [j for j in sub if pred[j].get("parse_ok", True)]
        for label, group in ((name, sub), (f"{name}@parsed", parsed)):      # 全部子集，以及只看解析成功的 JD
            for other in (args.main, "regex"):
                tp, fp, fn = skill_counts(gold, pred, group)
                t2, f2, n2 = skill_counts(gold, preds[other], group)
                subset_rows.append({"subset_run": label, "n_jds": len(group), "system": name, **_prf(tp, fp, fn)})
                subset_rows.append({"subset_run": label, "n_jds": len(group), "system": other, **_prf(t2, f2, n2)})
                if label == name:
                    tests.append({"system_a": name, "system_b": other, "subset_n": len(sub), **mcnemar(gold, pred, preds[other], sub)})
    pd.DataFrame(tests).to_csv(OUT / "paired_tests.csv", index=False, encoding="utf-8")
    if subset_rows:
        pd.DataFrame(subset_rows).drop_duplicates().to_csv(OUT / "metrics_subsets.csv", index=False, encoding="utf-8")

    # 标注质量旁证：金标准学历 vs 网站结构化学历字段
    site = meta.loc[ids, "edu_level_site"]
    pair = pd.DataFrame({"gold": [gold[j]["education"] for j in ids], "site": site.values})
    pair = pair[pair.site.isin(["大专", "本科", "硕士", "博士"])]
    pair = pair[pair.gold.isin(["大专", "本科", "硕士", "博士"])]
    report = {"jds_in_test": len(ids), "systems_evaluated": sorted(preds),
              "gold_skill_pairs": int(sum(len(gold[j]["skills"]) for j in ids)),
              "borderline_pairs_excluded": int(sum(len(gold[j].get("borderline", [])) for j in ids)),
              "edu_gold_vs_site_agreement": float((pair.gold == pair.site).mean()) if len(pair) else None,
              "edu_pairs_compared": int(len(pair))}
    (OUT / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    show = pd.DataFrame(summary)[["system", "precision", "recall", "f1", "macro_f1", "tech_f1", "exact_set_match",
                                  "role_acc", "role_macro_f1", "education_acc", "education_macro_f1",
                                  "exp_class_acc", "exp_class_macro_f1", "parse_ok_rate", "invalid_skill_mentions"]]
    pd.set_option("display.width", 250)
    print(show.round(3).to_string(index=False))
    print("\nbootstrap CI vs regex:\n", ci.round(3).to_string(index=False))
    print("\npaired tests:\n", pd.DataFrame(tests).round(4).to_string(index=False))
    print("\n", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
