"""报告用图（matplotlib，中文用微软雅黑）。每张图只在输入数据存在时生成，缺少的会提示。

用法：python -m src.visualize
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from src import config  # noqa: E402
from src.evaluate import DETECTORS, DOMAIN, GENERATORS, LABEL, SHORT, VARIANT_LABEL, base  # noqa: E402
from src.texts import OUT  # noqa: E402

ROOT = OUT.parents[1]
FIG = ROOT / "figures"
METRICS = OUT / "metrics"
GEN_LABEL = {config.MAIN: "Qwen3.6-35B-A3B（主）", "qwen9b": "Qwen3.5-9B", "glmz1": "GLM-Z1-9B", "gpt2023": "ChatGPT（2023）"}
ORDER = ["e1_para", "e2_deai", "e2_deai9b", "e3_style", "e4_typo", "e5_homoglyph", "e6_roundtrip", "e7_hybrid30", "e7_hybrid50", "hmix30", "hmix50"]


def setup() -> None:
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 160, "savefig.bbox": "tight", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  wrote", name)


def fig_main(main: pd.DataFrame) -> None:
    d = main.dropna(subset=["auroc"]).sort_values("auroc")
    fig, ax = plt.subplots(figsize=(6.4, 0.36 * len(d) + 0.8))
    y = np.arange(len(d))
    ax.barh(y, d.auroc, color="#4C72B0", height=0.6)
    ax.errorbar(d.auroc, y, xerr=[d.auroc - d.ci_lo, d.ci_hi - d.auroc], fmt="none", ecolor="k", capsize=3, lw=1)
    ax.set_yticks(y, [SHORT.get(n, n) for n in d.detector])
    ax.set_xlim(0.3, 1.02)
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("AUROC（test，主生成器 vs 人类；误差线为按题目自助法 95% 置信区间）")
    save(fig, "fig_main_auroc")


def fig_tpr(main: pd.DataFrame) -> None:
    d = main.dropna(subset=["auroc"])
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.bar(x - 0.2, d.tpr5, 0.4, label="TPR @ FPR = 5%", color="#DD8452")
    ax.bar(x + 0.2, d.tpr1, 0.4, label="TPR @ FPR = 1%", color="#55A868")
    ax.set_xticks(x, [SHORT.get(n, n) for n in d.detector], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("检出率")
    ax.legend(frameon=False)
    save(fig, "fig_tpr_fpr")


def fig_roc(wide: pd.DataFrame) -> None:
    test = base(wide, "test")
    y = (test.generator == config.MAIN).astype(int).values
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for name in DETECTORS:
        if test[name].isna().all():
            continue
        fpr, tpr, _ = roc_curve(y, test[name].values)
        ax.plot(fpr, tpr, lw=1.4, label=f"{SHORT.get(name, name)} ({roc_auc(y, test[name].values):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=0.8)
    ax.set_xlabel("假阳性率（人类文本被判为 AI 的比例）")
    ax.set_ylabel("真阳性率")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "fig_roc")


def roc_auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(s)
    return roc_auc_score(np.asarray(y)[m], np.asarray(s)[m])


def fig_cross(cross: pd.DataFrame) -> None:
    mat = cross.pivot(index="detector", columns="generator", values="auroc").reindex(index=DETECTORS, columns=GENERATORS)
    mat = mat.dropna(how="all")
    fig, ax = plt.subplots(figsize=(5.6, 0.36 * len(mat) + 1.0))
    im = ax.imshow(mat.values, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(GENERATORS)), [GEN_LABEL.get(g, g) for g in GENERATORS], rotation=15, ha="right")
    ax.set_yticks(range(len(mat)), [SHORT.get(n, n) for n in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.85 else "black")
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="grey")
    ax.set_title("AUROC：检测器（行）× 生成器（列），均在 test 上与人类比较", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    save(fig, "fig_cross_generator")


def fig_evasion(ev: pd.DataFrame) -> None:
    cols = ["base"] + [v for v in ORDER if v in set(ev.variant)]
    rows = DETECTORS + (["fusion"] if "fusion" in set(ev.detector) else [])
    mat = ev.pivot(index="detector", columns="variant", values="flag_rate").reindex(index=rows, columns=cols).dropna(how="all")
    fig, ax = plt.subplots(figsize=(0.95 * len(cols) + 2.2, 0.36 * len(mat) + 1.1))
    im = ax.imshow(mat.values, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [VARIANT_LABEL.get(v, v) for v in cols], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(mat)), ["多信号融合" if n == "fusion" else SHORT.get(n, n) for n in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else "black")
    ax.set_title("被判为 AI 的比例（%，阈值取 dev 上 FPR = 5%）；前 10 列是 AI 文本（越低规避越成功），后 2 列是以人类回答为主体的混合文本", fontsize=8)
    ax.axvline(sum(1 for v in cols if not v.startswith("hmix")) - 0.5, color="k", lw=1)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    save(fig, "fig_evasion")


def fig_shift(ev: pd.DataFrame, variants: list[str] = ("e1_para", "e2_deai", "e3_style", "e6_roundtrip")) -> None:
    sub = ev[ev.variant.isin(variants) & ev.detector.isin(["ngram_svm", "style_lr", "embed_lr", "judge9b"])]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(variants))
    w = 0.8 / sub.detector.nunique()
    for k, (det, part) in enumerate(sub.groupby("detector")):
        part = part.set_index("variant").reindex(variants)
        ax.bar(x + (k - sub.detector.nunique() / 2) * w, part["shift"], w, label=SHORT.get(det, det))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [VARIANT_LABEL.get(v, v) for v in variants], rotation=10, ha="right", fontsize=8)
    ax.set_ylabel("分数位移（改写后 − 原始）")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    save(fig, "fig_score_shift")


def fig_scores(wide: pd.DataFrame) -> None:
    test = wide[wide.split == "test"]
    groups = [("human", "base"), (config.MAIN, "base"), (config.MAIN, "e2_deai"), (config.MAIN, "e3_style"), (config.MAIN, "e6_roundtrip"), (config.MAIN, "e7_hybrid30")]
    names = ["人类", "AI 原始", "去 AI 味改写", "风格迁移", "回译", "人机混合 70%"]
    cols = ["#55A868", "#C44E52", "#DD8452", "#8172B3", "#937860", "#DA8BC3"]
    for det in ("ngram_svm", "style_lr", "judge9b"):
        if test[det].isna().all():
            continue
        data = [test[(test.generator == g) & (test.variant == v)][det].dropna().values for g, v in groups]
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        parts = ax.violinplot(data, showmedians=True, widths=0.8)
        for pc, c in zip(parts["bodies"], cols):
            pc.set_facecolor(c)
            pc.set_alpha(0.75)
        thr = pd.read_csv(METRICS / "main.csv").set_index("detector").thr5.get(det)
        if thr is not None:
            ax.axhline(thr, color="k", ls="--", lw=0.9)
            ax.text(len(groups) - 0.5, thr, "阈值（dev FPR 5%）", fontsize=7, va="bottom", ha="right")
        ax.set_xticks(range(1, len(groups) + 1), names, fontsize=8)
        ax.set_ylabel(f"{SHORT[det]} 分数")
        save(fig, f"fig_scores_{det}")


def fig_style(coef: pd.DataFrame) -> None:
    d = coef.assign(diff=lambda x: x.z_ai - x.z_human).sort_values("diff")
    d = pd.concat([d.head(10), d.tail(10)])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    colors = ["#C44E52" if v > 0 else "#55A868" for v in d["diff"]]
    ax.barh(d.label, d["diff"], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("标准化均值差（AI − 人类）；正值表示 AI 文本该特征更高")
    save(fig, "fig_style_features")


def fig_ngram(top: pd.DataFrame, k: int = 20) -> None:
    ai = top[top.side == "AI"].sort_values("weight").tail(k)
    hu = top[top.side == "人类"].sort_values("weight").head(k)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.2))
    axes[0].barh(ai.ngram, ai.weight, color="#C44E52")
    axes[0].set_title("指向 AI 的 n-gram（SVM 权重）", fontsize=9)
    axes[1].barh(hu.ngram[::-1], -hu.weight[::-1], color="#55A868")
    axes[1].set_title("指向人类的 n-gram", fontsize=9)
    for ax in axes:
        ax.tick_params(labelsize=7.5)
    save(fig, "fig_ngram_top")


def fig_base_rate(br: pd.DataFrame, main: pd.DataFrame) -> None:
    picks = main[main.detector.isin(["ngram_svm", "style_lr", "judge9b", "ppl_bits"]) & main.tpr5.notna()]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for r in picks.itertuples():
        part = br[br.detector == r.detector]
        ax.plot(part.prevalence, part.ppv, marker="o", label=f"{SHORT.get(r.detector, r.detector)}（TPR {r.tpr5:.2f}）")
    ax.plot([0, 0.5], [0, 0.5], color="grey", ls="--", lw=0.8)
    ax.set_xlabel("真实使用 AI 的学生比例（基础率）")
    ax.set_ylabel("被标记者中真正用了 AI 的比例（PPV）")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7.5)
    save(fig, "fig_base_rate")


def fig_domain(domains: pd.DataFrame) -> None:
    if domains.empty:
        return
    piv = domains.pivot(index="domain", columns="detector", values="auroc")
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(piv))
    w = 0.8 / piv.shape[1]
    for k, det in enumerate(piv.columns):
        ax.bar(x + (k - piv.shape[1] / 2) * w, piv[det], w, label=SHORT.get(det, det))
    ax.set_xticks(x, [DOMAIN.get(d, d) for d in piv.index], rotation=10)
    ax.set_ylim(0.3, 1.05)
    ax.set_ylabel("AUROC")
    ax.set_title("分领域 AUROC（test，主生成器 vs 人类）", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=4)
    save(fig, "fig_domain")


def fig_watermark() -> None:
    path = OUT / "watermark" / "metrics.csv"
    if not path.exists():
        return
    m = pd.read_csv(path)
    m = m[m.attack != "AUROC_vs_clean"]
    attacks = ["none", "sub10", "sub20", "sub30", "del30", "zero_width", "paraphrase"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, scheme, title in zip(axes, ("lefthash", "selfhash"), ("lefthash（上下文相关绿名单）", "selfhash（静态绿名单）")):
        for cond, color in (("clean", "#55A868"), ("lefthash_1", "#FFBE7A"), ("lefthash_2", "#DD8452"), ("lefthash_4", "#C44E52"),
                            ("selfhash_1", "#8DE5A1"), ("selfhash_2", "#55A868"), ("selfhash_4", "#117733")):
            part = m[(m.scheme == scheme) & (m.condition == cond)].set_index("attack").reindex([a for a in attacks if a != "paraphrase"])
            if part.detect_rate.notna().any():
                label = "无水印对照" if cond == "clean" else cond.replace(scheme, "δ=")
                ax.plot(range(len(part)), part.detect_rate.values, marker="o", color=color, label=label)
        ax.set_xticks(range(len(attacks) - 1), ["无扰动", "换字 10%", "换字 20%", "换字 30%", "删字 30%", "零宽字符"], rotation=25, ha="right", fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("检出率（z ≥ 4）")
    axes[1].legend(frameon=False, fontsize=7, loc="center left")
    save(fig, "fig_watermark")


def fig_lm() -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for name in ("minizh_a", "minizh_b"):
        path = OUT / "lm" / f"{name}_history.json"
        if path.exists():
            h = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
            ax.plot(h.step, h.loss_eval, marker="o", ms=3, label=f"{name} 验证损失")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("每字符负对数似然（nat）")
    ax.legend(frameon=False)
    save(fig, "fig_lm_curve")


def main() -> None:
    setup()
    wide = pd.read_csv(METRICS / "scores_all.csv")
    main_table = pd.read_csv(METRICS / "main.csv")
    fig_main(main_table)
    fig_tpr(main_table)
    fig_roc(wide)
    fig_cross(pd.read_csv(METRICS / "cross_generator.csv"))
    ev = pd.read_csv(METRICS / "evasion.csv")
    fig_evasion(ev)
    fig_shift(ev)
    fig_scores(wide)
    fig_style(pd.read_csv(OUT / "style_coef.csv"))
    fig_ngram(pd.read_csv(OUT / "ngram_top.csv"))
    fig_base_rate(pd.read_csv(METRICS / "base_rate.csv"), main_table)
    fig_domain(pd.read_csv(METRICS / "domains.csv"))
    fig_watermark()
    fig_lm()


if __name__ == "__main__":
    main()
