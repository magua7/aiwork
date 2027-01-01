"""评估：把所有检测器的分数汇总到 texts.csv 上，算指标、做统计检验，输出到 data/outputs/metrics/。

指标（分数越高越像 AI）：
  AUROC                 test 上主生成器（主生成器）AI vs 人类
  TPR@FPR=5% / 1%       阈值在 dev 的 base 行上按人类分数分位数确定，再到 test 上算 AI 的检出率
  ACC、FPR              阈值取 dev 上使 TPR−FPR 最大的点
  95% CI                按题号重采样的自助法（同一道题的人类回答和 AI 回答一起进出）
其他表：跨生成器、分领域、“去 AI 味”各手段的检出率变化、防御预处理、多信号融合、基础率与阳性预测值、检测器一致性。

用法：python -m src.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.detectors import embed
from src.texts import OUT, TEXTS
from src.textutil import char_ngrams, has_markdown

ROOT = OUT.parents[1]
SCORES = OUT / "scores"
METRICS = OUT / "metrics"
SIM_METRIC = ["bge-m3 余弦"]                        # 规避代价表的相似度指标；向量化接口不可用时会改为 Jaccard
DETECTORS = ["ngram_svm", "style_lr", "embed_lr", "ppl_bits", "burst", "binoculars", "judge9b", "judge36", "dna_ngram", "dna_embed"]
LABEL = {"ngram_svm": "字符 n-gram + SVM", "style_lr": "风格特征 + 逻辑回归", "embed_lr": "句向量 + 逻辑回归", "ppl_bits": "困惑度（MiniZH）",
         "burst": "突发性（MiniZH）", "binoculars": "Binoculars（MiniZH×2）", "judge9b": "LLM 判别（Qwen3.5-9B）",
         "judge36": "LLM 判别（Qwen3.6-35B-A3B）", "dna_ngram": "重生成比对（n-gram）", "dna_embed": "重生成比对（句向量）"}
GENERATORS = [config.MAIN, "qwen9b", "glmz1", "gpt2023"]
DOMAIN = {"baike": "百科", "open_qa": "开放问答", "psychology": "心理学", "medicine": "医学", "finance": "金融", "nlpcc_dbqa": "百科问答", "law": "法律"}
SHORT = {"ngram_svm": "n-gram+SVM", "style_lr": "风格特征", "embed_lr": "句向量", "ppl_bits": "困惑度", "burst": "突发性",
         "binoculars": "Binoculars", "judge9b": "LLM 判别 9B", "judge36": "LLM 判别 35B", "dna_ngram": "重生成 n-gram", "dna_embed": "重生成 句向量"}
VARIANT_LABEL = {"base": "原始 AI 文本", "e1_para": "通用同义改写", "e2_deai": "“去 AI 味”提示词改写（35B-A3B）", "e2_deai9b": "“去 AI 味”提示词改写（9B）",
                 "e3_style": "风格迁移生成", "e4_typo": "模拟人工笔误", "e5_homoglyph": "同形字 + 零宽字符", "e6_roundtrip": "回译 中→英→中",
                 "e7_hybrid30": "人机混合（70% AI）", "e7_hybrid50": "人机混合（50% AI）", "hmix30": "人类为主（30% AI 句）",
                 "hmix50": "人类为主（50% AI 句）"}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    texts = pd.read_csv(TEXTS)
    wide = texts[["tid", "qid", "split", "domain", "generator", "variant", "label"]].copy()
    for name in DETECTORS:
        path = SCORES / f"{name}.csv"
        wide[name] = pd.read_csv(path).set_index("tid").score.reindex(wide.tid).values if path.exists() else np.nan
    defended = {}
    for name in DETECTORS:
        path = SCORES / f"{name}_defended.csv"
        if path.exists():
            defended[name] = pd.read_csv(path).set_index("tid").score
    for name, series in defended.items():
        wide[f"{name}__def"] = series.reindex(wide.tid).values
    return texts, wide


def base(wide: pd.DataFrame, split: str, generator: str = config.MAIN) -> pd.DataFrame:
    """某个划分里 generator 的原始 AI 文本 + 人类原始文本。"""
    return wide[(wide.split == split) & (wide.variant == "base") & (wide.generator.isin([generator, "human"]))]


def auroc(y, s) -> float:
    mask = ~np.isnan(s)
    return float(roc_auc_score(np.asarray(y)[mask], np.asarray(s)[mask])) if len(set(np.asarray(y)[mask])) == 2 else float("nan")


def bootstrap_auroc(y, s, groups, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng, vals = np.random.default_rng(seed), []
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    mask = ~np.isnan(s)
    y, s, groups = y[mask], s[mask], groups[mask]
    unique = np.unique(groups)
    for _ in range(n):
        pick = rng.choice(unique, len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        if len(set(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def threshold_at_fpr(human_scores, fpr: float) -> float:
    return float(np.quantile(np.asarray(human_scores)[~np.isnan(human_scores)], 1 - fpr))


def youden_threshold(y_dev, s_dev) -> float:
    """dev 上使 TPR−FPR 最大的阈值；两类在 dev 上完全分开时取间隔中点（比取边界更稳）。"""
    y, s = np.asarray(y_dev), np.asarray(s_dev)
    mask = ~np.isnan(s)
    y, s = y[mask], s[mask]
    if y.all() or (~y).all():
        return float(np.median(s))
    if s[y == 1].min() > s[y == 0].max():
        return float((s[y == 1].min() + s[y == 0].max()) / 2)
    order = np.argsort(s)
    y = y[order]
    tpr = np.cumsum(y) / max(y.sum(), 1)
    fpr = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    best = np.argmax(tpr - fpr)
    return float(np.sort(s)[best])


def rates(y, s, thr: float) -> dict:
    y, s = np.asarray(y), np.asarray(s)
    mask = ~np.isnan(s)
    y, s = y[mask].astype(bool), s[mask]
    flag = s >= thr
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    return {"tpr": tp / max(int(y.sum()), 1), "fpr": fp / max(int((~y).sum()), 1), "tp": tp, "fp": fp,
            "acc": (tp + int((~flag & ~y).sum())) / max(len(y), 1), "n": int(len(y))}


def main_table(wide: pd.DataFrame) -> pd.DataFrame:
    dev, test = base(wide, "dev"), base(wide, "test")
    rows = []
    for name in DETECTORS:
        if wide[name].isna().all() or dev[dev.generator == "human"][name].isna().all():
            print(f"  skip {name}: no dev scores"); continue
        thr5, thr1 = threshold_at_fpr(dev[dev.generator == "human"][name], 0.05), threshold_at_fpr(dev[dev.generator == "human"][name], 0.01)
        thr_acc = youden_threshold((dev.generator == config.MAIN).astype(int), dev[name])
        y, s, g = (test.generator == config.MAIN).astype(int).values, test[name].values, test.qid.values
        if np.isnan(s).mean() > 0.2:
            print(f"  skip {name}: too many missing scores"); continue
        lo, hi = bootstrap_auroc(y, s, g)
        r5, r1, ra = rates(y, s, thr5), rates(y, s, thr1), rates(y, s, thr_acc)
        # 方向校正：零样本方法按文献定义的分数方向不一定成立；允许在 dev 上根据 AUROC 选择“高分像 AI”还是“低分像 AI”，
        # 再在 test 上用对应侧的阈值（人类分数的 5% 分位）算检出率。监督式与 LLM 判别器的方向由训练或提示词固定，不需要校正。
        a = auroc(y, s)
        dev_auroc = auroc((dev.generator == config.MAIN).astype(int), dev[name])
        flip = dev_auroc < 0.5
        thr_lo = threshold_at_fpr(-dev[dev.generator == "human"][name].values, 0.05) if flip else np.nan
        tpr5_lo = float(np.nanmean(s[y == 1] <= -thr_lo)) if flip else np.nan
        rows.append({"detector": name, "label": LABEL[name], "auroc": a, "ci_lo": lo, "ci_hi": hi,
                     "tpr5": r5["tpr"], "tpr1": r1["tpr"], "acc": ra["acc"], "fpr_at_acc": ra["fpr"], "thr5": thr5, "thr_acc": thr_acc,
                     "auroc_dev": dev_auroc, "auroc_corr": max(a, 1 - a) if flip else a, "tpr5_corr": tpr5_lo if flip else r5["tpr"],
                     "flipped": bool(flip)})
    return pd.DataFrame(rows)


def cross_generator(wide: pd.DataFrame) -> pd.DataFrame:
    dev = base(wide, "dev")
    test = wide[(wide.split == "test") & (wide.variant == "base")]
    rows = []
    for name in DETECTORS:
        if wide[name].isna().all():
            continue
        thr5 = threshold_at_fpr(dev[dev.generator == "human"][name], 0.05)
        for gen in GENERATORS:
            part = test[test.generator.isin([gen, "human"])]
            y, s = (part.generator == gen).astype(int).values, part[name].values
            rows.append({"detector": name, "generator": gen, "auroc": auroc(y, s), "tpr5": rates(y, s, thr5)["tpr"],
                         "n_ai": int(y.sum()), "n_pairs": int(part.qid.nunique())})
    return pd.DataFrame(rows)


def by_domain(wide: pd.DataFrame, detectors: list[str]) -> pd.DataFrame:
    test = base(wide, "test")
    rows = []
    for name in detectors:
        for domain, part in test.groupby("domain"):
            if part.qid.nunique() < 8:
                continue
            rows.append({"detector": name, "domain": domain, "auroc": auroc((part.generator == config.MAIN).astype(int), part[name]),
                         "n": int(part.qid.nunique())})
    return pd.DataFrame(rows)


def format_only() -> dict:
    """只看原始文本有没有 Markdown 格式：最廉价、也最容易被去掉的“AI 痕迹”。"""
    texts = pd.read_csv(TEXTS)
    part = texts[(texts.split == "test") & (texts.variant == "base")]
    out = {}
    for gen in GENERATORS:
        sub = part[part.generator.isin([gen, "human"])]
        s = sub.text.map(has_markdown).astype(float)
        y = (sub.generator == gen).astype(int)
        out[gen] = {"auroc": auroc(y, s), "ai_markdown_rate": float(s[y == 1].mean()), "human_markdown_rate": float(s[y == 0].mean())}
    return out


def evasion(wide: pd.DataFrame, name: str, fpr: float = 0.05) -> tuple[float, dict]:
    dev = base(wide, "dev")
    thr = threshold_at_fpr(dev[dev.generator == "human"][name], fpr)
    test = wide[wide.split == "test"]
    out = {}
    base_ai = test[(test.generator == config.MAIN) & (test.variant == "base")]
    for variant in VARIANT_LABEL:
        part = test[(test.variant == variant) & test.generator.isin([config.MAIN, "human"])]
        if part.empty:
            continue
        ref = base_ai if (part.generator == config.MAIN).any() else test[(test.variant == "base") & (test.generator == "human")]
        merged = part.merge(ref[["qid", name]], on="qid", suffixes=("", "_ref"))
        merged = merged[merged[name].notna() & merged[f"{name}_ref"].notna()]
        if merged.empty:
            continue
        r = rates((merged.generator == config.MAIN).astype(int), merged[name], thr)
        # flag_rate：AI 侧（主生成器的行）被判为 AI 的比例；只有人类为主的混合文本时取人类侧
        ai_side, hu_side = merged[merged.generator == config.MAIN], merged[merged.generator == "human"]
        side = ai_side if len(ai_side) else hu_side
        out[variant] = {"flag_rate": float((side[name] >= thr).mean()), "mean_score": float(side[name].mean()),
                        "shift": float((side[name] - side[f"{name}_ref"]).mean()),
                        "shift_human": float((hu_side[name] - hu_side[f"{name}_ref"]).mean()) if len(hu_side) else np.nan,
                        "flag_human": float((hu_side[name] >= thr).mean()) if len(hu_side) else np.nan,
                        "tpr": r["tpr"], "fpr": r["fpr"], "n": int(len(side))}
    return thr, out


def similarity(a: list[str], b: list[str]) -> np.ndarray:
    """语义相似度：有向量化接口时用 bge-m3 余弦；接口不可用时退化为字符二元组 Jaccard（报告里要注明用的是哪一种）。"""
    try:
        va, vb = embed(a), embed(b)
        return (va * vb).sum(axis=1)
    except Exception:                                       # noqa: BLE001
        SIM_METRIC[0] = "字符二元组 Jaccard（向量化接口不可用时的替代指标）"
        grams = lambda t: set(char_ngrams(t, 2))             # noqa: E731
        return np.array([len(grams(x) & grams(y)) / max(len(grams(x) | grams(y)), 1) for x, y in zip(a, b)])


def evasion_cost() -> pd.DataFrame:
    """规避的代价：与原文的语义相似度（bge-m3 余弦）和长度比。"""
    texts = pd.read_csv(TEXTS)
    test = texts[(texts.split == "test") & texts.generator.isin([config.MAIN, "human"])]
    rows = []
    for generator in (config.MAIN, "human"):
        ref = test[(test.generator == generator) & (test.variant == "base")].set_index("qid")
        for variant in [v for v in VARIANT_LABEL if v != "base"]:
            part = test[(test.generator == generator) & (test.variant == variant)]
            if part.empty:
                continue
            base_plain = [ref.loc[q, "plain"] for q in part.qid]
            sim = similarity(list(part.plain), base_plain)
            rows.append({"generator": generator, "variant": variant, "similarity": float(np.nanmean(sim)), "metric": SIM_METRIC[0],
                         "len_ratio": float(np.mean(part.plain.str.len().values / np.array([len(p) for p in base_plain]))),
                         "n": int(len(part))})
    return pd.DataFrame(rows)


def defense(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dev = base(wide, "dev")
    for name in DETECTORS:
        if f"{name}__def" not in wide:
            continue
        thr = threshold_at_fpr(dev[dev.generator == "human"][name], 0.05)
        thr_def = threshold_at_fpr(dev[dev.generator == "human"][f"{name}__def"], 0.05)
        for variant in ("base", "e5_homoglyph"):
            for generator in (config.MAIN, "human"):
                part = wide[(wide.split == "test") & (wide.variant == variant) & (wide.generator == generator)]
                if part.empty:
                    continue
                rows.append({"detector": name, "variant": variant, "generator": generator,
                             "flag_plain": float((part[name] >= thr).mean()), "flag_defended": float((part[f"{name}__def"] >= thr_def).mean()),
                             "n": int(len(part))})
    return pd.DataFrame(rows)


def fusion(wide: pd.DataFrame) -> pd.DataFrame:
    """多信号融合：dev 上训练的逻辑回归（标准化后的各检测器分数），test 上评估；只用齐全的行。
    模型参数存到 metrics/fusion_model.json（教师端流程 src/workflow.py 用同样的参数）。"""
    scope = wide[wide.split.isin(["dev", "test"]) & wide.generator.isin([config.MAIN, "human"])]
    names = [n for n in DETECTORS if not scope[n].isna().any()]          # 只用 dev/test 全部行上都有分数的检测器
    dev, test = base(wide, "dev"), base(wide, "test")
    scaler = StandardScaler().fit(dev[names])
    y_dev = (dev.generator == config.MAIN).astype(int)
    clf = LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced").fit(scaler.transform(dev[names]), y_dev)
    s_dev = clf.predict_proba(scaler.transform(dev[names]))[:, 1]
    s = clf.predict_proba(scaler.transform(test[names]))[:, 1]
    y = (test.generator == config.MAIN).astype(int).values
    thr = threshold_at_fpr(s_dev[y_dev.values == 0], 0.05)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "fusion_model.json").write_text(json.dumps(
        {"names": names, "mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist(), "coef": clf.coef_[0].tolist(),
         "intercept": float(clf.intercept_[0]), "thr_fpr5": thr}, ensure_ascii=False, indent=1), encoding="utf-8")
    # 融合分数在各规避手段上的表现（与单个检测器同一张表）
    rows = []
    all_test = wide[wide.split == "test"]
    for variant in VARIANT_LABEL:
        part = all_test[(all_test.variant == variant) & all_test.generator.isin([config.MAIN, "human"])].dropna(subset=names)
        if part.empty:
            continue
        s_all = clf.predict_proba(scaler.transform(part[names]))[:, 1]
        r = rates((part.generator == config.MAIN).astype(int).values, s_all, thr)
        ai_side = part[part.generator == config.MAIN]
        side_score = s_all[(part.generator == config.MAIN).values] if len(ai_side) else s_all
        rows.append({"detector": "fusion", "variant": variant, "flag_rate": float((side_score >= thr).mean()), "tpr": r["tpr"], "fpr": r["fpr"],
                     "mean_score": float(side_score.mean()), "shift": np.nan, "thr5": thr, "n": int(len(side_score))})
    return pd.DataFrame([{"model": "逻辑回归融合", "auroc": auroc(y, s), "n": int(len(test)), "tpr5": rates(y, s, thr)["tpr"],
                          "weights": json.dumps({n: round(float(w), 3) for n, w in zip(names, clf.coef_[0])}, ensure_ascii=False)}]), pd.DataFrame(rows)


def base_rate(main: pd.DataFrame) -> pd.DataFrame:
    """基础率谬误：同样的 TPR / FPR，在不同“真实使用 AI 的学生比例”下，被标记的人里有多少是真的。"""
    rows = []
    for r in main.itertuples():
        for prev in (0.05, 0.10, 0.20, 0.50):
            ppv = r.tpr5 * prev / max(r.tpr5 * prev + 0.05 * (1 - prev), 1e-9)
            rows.append({"detector": r.detector, "prevalence": prev, "ppv": ppv, "tpr": r.tpr5, "fpr": 0.05,
                         "missed_per_100_ai": 100 * (1 - r.tpr5), "false_flags_per_100_innocent": 5.0})
    return pd.DataFrame(rows)


def agreement(wide: pd.DataFrame) -> dict:
    test = base(wide, "test")
    names = [n for n in DETECTORS if not test[n].isna().all()]
    corr = pd.DataFrame([[spearmanr(test[a], test[b]).correlation for b in names] for a in names], index=names, columns=names)
    corr.to_csv(METRICS / "agreement.csv", encoding="utf-8")
    return {"spearman": corr.round(3).to_dict()}


def mcnemar(wide: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """同一阈值策略（dev 上 FPR=5%）下，各检测器在 test 上的判定是否显著不同（McNemar，正态近似）。"""
    dev, test = base(wide, "dev"), base(wide, "test")
    thr = {r.detector: r.thr5 for r in main.itertuples()}
    names = list(thr)
    flags = {n: (test[n] >= thr[n]).values for n in names}
    correct = {n: flags[n] == (test.generator == config.MAIN).values for n in names}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if correct[a].sum() == correct[b].sum() and (correct[a] == correct[b]).all():
                continue
            n01 = int((correct[a] & ~correct[b]).sum())
            n10 = int((~correct[a] & correct[b]).sum())
            if n01 + n10 == 0:
                continue
            z = (n01 - n10) / np.sqrt(n01 + n10)
            rows.append({"a": a, "b": b, "a_only": n01, "b_only": n10, "p": float(2 * norm.sf(abs(z)))})
    return pd.DataFrame(rows)


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    texts, wide = load()
    wide.to_csv(METRICS / "scores_all.csv", index=False, encoding="utf-8")
    main_df = main_table(wide)
    main_df.to_csv(METRICS / "main.csv", index=False, encoding="utf-8")
    cross_generator(wide).to_csv(METRICS / "cross_generator.csv", index=False, encoding="utf-8")
    by_domain(wide, ["ngram_svm", "style_lr", "embed_lr", "judge36"]).to_csv(METRICS / "domains.csv", index=False, encoding="utf-8")
    fmt = format_only()
    ev_rows = []
    for name in main_df.detector:
        thr, out = evasion(wide, name)
        for variant, v in out.items():
            ev_rows.append({"detector": name, "variant": variant, **v, "thr5": thr})
    fusion_df, fusion_ev = fusion(wide)
    ev_rows.extend(fusion_ev.to_dict("records"))
    pd.DataFrame(ev_rows).to_csv(METRICS / "evasion.csv", index=False, encoding="utf-8")
    evasion_cost().to_csv(METRICS / "evasion_cost.csv", index=False, encoding="utf-8")
    defense(wide).to_csv(METRICS / "defense.csv", index=False, encoding="utf-8")
    fusion_df.to_csv(METRICS / "fusion.csv", index=False, encoding="utf-8")
    base_rate(main_df).to_csv(METRICS / "base_rate.csv", index=False, encoding="utf-8")
    agreement(wide)
    mcnemar(wide, main_df).to_csv(METRICS / "mcnemar.csv", index=False, encoding="utf-8")
    counts = texts.groupby(["split", "label", "variant"]).size().reset_index(name="n")
    counts.to_csv(METRICS / "counts.csv", index=False, encoding="utf-8")
    summary = {"rows": int(len(texts)), "format_only": fmt,
               "test_pairs_main": int(base(wide, "test").qid.nunique()),
               "auroc_fusion": float(fusion_df.auroc.iloc[0]), "tpr5_fusion": float(fusion_df.tpr5.iloc[0])}
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(main_df.round(3).to_string())
    print("format-only:", json.dumps(fmt, ensure_ascii=False))


if __name__ == "__main__":
    main()
