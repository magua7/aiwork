"""由 data/outputs/metrics/*.csv 等生成报告用的 LaTeX 表格（report/tables/*.tex）和数字宏（report/macros.tex）。

报告正文不手写任何实验数字，全部引用这里的宏或表。
用法：python -m src.report_tables
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.evaluate import DETECTORS, DOMAIN, GENERATORS, LABEL, SHORT, VARIANT_LABEL
from src.texts import OUT
from src.usage import table as usage_table

ROOT = OUT.parents[1]
METRICS = OUT / "metrics"
TAB = ROOT / "report" / "tables"
GEN = {config.MAIN: "Qwen3.6-35B-A3B（主）", "qwen9b": "Qwen3.5-9B", "glmz1": "GLM-Z1-9B", "gpt2023": "ChatGPT-2023"}
GEN_SHORT = {config.MAIN: "Qwen3.6-35B-A3B", "qwen9b": "Qwen3.5-9B", "glmz1": "GLM-Z1-9B", "gpt2023": "ChatGPT-2023"}
VARIANT_KEY = {"base": "Base", "e1_para": "EOnePara", "e2_deai": "ETwoDeai", "e2_deai9b": "ETwoDeaiNineB", "e3_style": "EThreeStyle",
               "e4_typo": "EFourTypo", "e5_homoglyph": "EFiveHomoglyph", "e6_roundtrip": "ESixRoundtrip", "e7_hybrid30": "ESevenHybridThirty",
               "e7_hybrid50": "ESevenHybridFifty", "hmix30": "HmixThirty", "hmix50": "HmixFifty"}
GEN_KEY = {"qwen36": "QwenThirtySix", "qwen9b": "QwenNineB", "glmz1": "GlmzOne", "gpt2023": "GptTwoZeroTwoThree"}
EV_ORDER = ["base", "e1_para", "e2_deai", "e2_deai9b", "e3_style", "e4_typo", "e5_homoglyph", "e6_roundtrip", "e7_hybrid30", "e7_hybrid50", "hmix30", "hmix50"]


def write(name: str, body: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")


def camel(name: str) -> str:
    special = {"judge9b": "JudgeNineB", "judge36": "JudgeThirtySix", "dna_ngram": "DnaNgram", "dna_embed": "DnaEmbed", "fusion": "Fusion",
               "ngram_svm": "NgramSvm", "style_lr": "StyleLr", "embed_lr": "EmbedLr", "ppl_bits": "PplBits", "burst": "Burst", "binoculars": "Binoculars"}
    return special[name]


def pct(x: float, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{round(x * 100, digits) + 0.0:.{digits}f}"  # +0.0 消去 "-0"


def num(x: float, digits: int = 2) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main_table() -> None:
    d = pd.read_csv(METRICS / "main.csv")
    rows = []
    for r in d.itertuples():
        corr = f"{num(r.auroc_corr, 3)} / {pct(r.tpr5_corr)}" if pd.notna(getattr(r, "auroc_corr", None)) and getattr(r, "flipped", False) else "--"
        rows.append(f"{LABEL[r.detector]} & {num(r.auroc, 3)} [{num(r.ci_lo, 3)}, {num(r.ci_hi, 3)}] & {pct(r.tpr5)} & {pct(r.tpr1)} & "
                    f"{pct(r.acc)}（{pct(r.fpr_at_acc)}） & {corr} \\\\")
    write("main", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule 检测器 & AUROC [95\\% CI] & TPR@5\\% & TPR@1\\% & 准确率（此时 FPR） & 方向校正后 AUROC / TPR@5\\% \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def cross_table() -> None:
    d = pd.read_csv(METRICS / "cross_generator.csv")
    piv = d.pivot(index="detector", columns="generator", values="auroc").reindex(index=DETECTORS, columns=GENERATORS)
    tpr = d.pivot(index="detector", columns="generator", values="tpr5").reindex(index=DETECTORS, columns=GENERATORS)
    n = d.groupby("generator").n_ai.first()
    rows = []
    for det in piv.index:
        cells = []
        for g in GENERATORS:
            a, t = piv.loc[det, g], tpr.loc[det, g]
            cells.append(f"{num(a, 2)} / {pct(t, 0)}" if not (pd.isna(a) and pd.isna(t)) else "--")
        rows.append(f"{SHORT[det]} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(GEN_SHORT[g] for g in GENERATORS)
    write("cross", "\\begin{tabular}{@{}l" + "c" * len(GENERATORS) + "@{}}\n\\toprule 检测器 & " + head + " \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def evasion_table(dets: list[str] = ("ngram_svm", "style_lr", "embed_lr", "dna_ngram", "fusion")) -> None:
    d = pd.read_csv(METRICS / "evasion.csv")
    piv = d.pivot(index="detector", columns="variant", values="flag_rate")
    shift = d.pivot(index="detector", columns="variant", values="shift")
    dets = [x for x in dets if x in piv.index]
    cols = [v for v in EV_ORDER if v in piv.columns]
    rows = []
    for v in cols:
        cells = []
        for det in dets:
            rate, delta = piv.loc[det, v], shift.loc[det, v]
            cells.append(pct(rate, 0) if (v == "base" or pd.isna(delta)) else f"{pct(rate, 0)} ({delta:+.2f})")
        label = VARIANT_LABEL[v].replace("%", "\\%")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(SHORT.get(x, "多信号融合") for x in dets)
    write("evasion", "\\begin{tabular}{@{}l" + "r" * len(dets) + "@{}}\n\\toprule 处理手段 & " + head + " \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def cost_table() -> None:
    rows = []
    total = 0.0
    for r in usage_table().itertuples():
        total += r.cost_cny
        folder = r.folder.replace("_", "\\_")
        rows.append(f"{folder} & {r.model} & {r.ok}/{r.requests} & {r.prompt_tokens:,} & {r.completion_tokens:,} & {r.cost_cny:.2f} \\\\")
    write("cost", "\\begin{tabular}{@{}llrrrr@{}}\n\\toprule 阶段 & 模型 & 成功 / 请求 & 输入 token & 输出 token & 费用 / 元 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\midrule\n合计 & & & & & " + f"{total:.2f}" + " \\\\\n\\bottomrule\n\\end{tabular}")


def data_table() -> None:
    pairs = pd.read_csv(ROOT / "data" / "processed" / "hc3_pairs.csv")
    t = pairs.pivot_table(index="domain", columns="split", values="qid", aggfunc="count", fill_value=0)
    t["total"] = t.sum(axis=1)
    med = pairs.groupby("domain").human_len.median()
    rows = [f"{DOMAIN.get(d, d)} & {int(r.train)} & {int(r.dev)} & {int(r.test)} & {int(r.pool)} & {int(r.total)} & {med[d]:.0f} \\\\" for d, r in t.iterrows()]
    rows.append(f"合计 & {int(t.train.sum())} & {int(t.dev.sum())} & {int(t.test.sum())} & {int(t.pool.sum())} & {int(t.total.sum())} & {pairs.human_len.median():.0f} \\\\")
    write("data", "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule 领域 & train & dev & test & pool & 合计 & 人类回答字数中位数 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    ans = pd.read_csv(OUT / "ai_answers.csv")
    ok = ans[ans.ok].assign(n=lambda x: x.text.str.len())
    rows = [f"{GEN.get(g, g)} & {len(p)} & {p.n.mean():.0f} & {p.n.median():.0f} & {p.split.value_counts().get('test', 0)} \\\\"
            for g, p in ok.groupby("generator") if g in GEN]
    gpt = pd.read_csv(OUT / "texts.csv")
    gpt = gpt[(gpt.generator == "gpt2023")]
    if len(gpt):
        rows.append(f"{GEN['gpt2023']} & {len(gpt)} & {gpt.plain.str.len().mean():.0f} & {gpt.plain.str.len().median():.0f} & {(gpt.split == 'test').sum()} \\\\")
    rows.append(f"人类（HC3） & {int((pairs.split != 'pool').sum())} & {pairs[pairs.split != 'pool'].human.str.len().mean():.0f} & "
                f"{pairs[pairs.split != 'pool'].human.str.len().median():.0f} & {(pairs.split == 'test').sum()} \\\\")
    write("samples", "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule 来源 & 有效条数 & 平均字数 & 中位字数 & 其中 test \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def defense_table() -> None:
    path = METRICS / "defense.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    d = d[d.variant == "e5_homoglyph"]
    piv = d.pivot(index="detector", columns="generator", values=["flag_plain", "flag_defended"])
    rows = []
    for det in piv.index:
        g = lambda col, gen: pct(piv.loc[det].get((col, gen), np.nan), 0)  # noqa: E731
        rows.append(f"{SHORT.get(det, det)} & {g('flag_plain', config.MAIN)} & {g('flag_defended', config.MAIN)} & "
                    f"{g('flag_plain', 'human')} & {g('flag_defended', 'human')} \\\\")
    write("defense", "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule & \\multicolumn{2}{c}{AI 文本被判为 AI} & \\multicolumn{2}{c}{人类文本被误判} \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} 检测器 & 原始输入 & 预处理后 & 原始输入 & 预处理后 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def base_rate_table() -> None:
    d = pd.read_csv(METRICS / "base_rate.csv")
    main = pd.read_csv(METRICS / "main.csv").set_index("detector")
    picks = [x for x in ("ngram_svm", "style_lr", "judge9b", "ppl_bits") if x in main.index]
    rows = []
    for det in picks:
        cells = [pct(d[(d.detector == det) & (d.prevalence == p)].ppv.iloc[0], 0) for p in (0.05, 0.10, 0.20, 0.50)]
        r = main.loc[det]
        rows.append(f"{SHORT[det]}（TPR {pct(r.tpr5, 0)}\\%） & " + " & ".join(cells) + " \\\\")
    write("base_rate", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule & \\multicolumn{4}{c}{真实使用 AI 的比例（基础率）} \\\\\n\\cmidrule(lr){2-5} "
          "检测器（FPR 固定 5\\%） & 5\\% & 10\\% & 20\\% & 50\\% \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def watermark_table() -> None:
    path = OUT / "watermark" / "metrics.csv"
    if not path.exists():
        return
    m = pd.read_csv(path)
    attacks = ["none", "sub10", "sub20", "sub30", "del30", "zero_width", "paraphrase"]
    rows = []
    for scheme, name in (("lefthash", "上下文相关绿名单（lefthash）"), ("selfhash", "静态绿名单（selfhash）")):
        for cond, label in (("clean", "无水印对照"), ("lefthash_1", "$\\delta$=1"), ("lefthash_2", "$\\delta$=2"), ("lefthash_4", "$\\delta$=4")):
            if cond != "clean" and not cond.startswith(scheme):
                continue
            part = m[(m.scheme == scheme) & (m.condition == cond)].set_index("attack")
            cells = [pct(part.detect_rate.get(a, np.nan), 0) for a in attacks]
            bits = pd.read_csv(OUT / "watermark" / "texts.csv")
            sub = bits[bits.condition == cond]
            bpc = sub.bits_per_char.mean()
            ttr = sub.text.map(lambda s: len(set(s)) / max(len(s), 1)).mean()
            rows.append(f"{name if cond != 'clean' else ''} & {label} & {num(bpc, 2)} & {num(ttr, 2)} & " + " & ".join(cells) + " \\\\")
    write("watermark", "\\begin{tabular}{@{}llrrrrrrrrr@{}}\n\\toprule 方案 & 条件 & bit/字 & 字符型例比 & 无扰动 & 换字 10\\% & 换字 20\\% & 换字 30\\% & 删字 30\\% & 零宽字符 & 模型改写 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def style_table(k: int = 12) -> None:
    c = pd.read_csv(OUT / "style_coef.csv")
    c["diff"] = c.z_ai - c.z_human
    c = pd.concat([c.sort_values("diff").head(k), c.sort_values("diff").tail(k)])
    rows = [f"{r.label} & {r.mean_human:.2f} & {r.diff:+.2f} & {r.coef:+.2f} \\\\" for r in c.itertuples()]
    write("style", "\\begin{tabular}{@{}lrrr@{}}\n\\toprule 风格特征 & 训练集均值 & 标准化均值差（AI−人类） & 逻辑回归系数 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def lm_table() -> None:
    rows = []
    for name in ("minizh_a", "minizh_b"):
        path = OUT / "lm" / f"{name}_meta.json"
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            label = name.replace("_", "\\_")
            rows.append(f"{label} & {m['params'] / 1e6:.2f} & {m['vocab_size']:,} & {m['chars']:,} & {m['epochs']} & {m['loss_eval_final']:.3f} & "
                        f"{m['bits_per_char']:.2f} & {m['train_minutes']:.0f} \\\\")
    write("lm", "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule 模型 & 参数量 / 百万 & 词表 & 训练字数 & 轮数 & 验证损失 & bit/字 & CPU 训练分钟 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def macros() -> None:
    main = pd.read_csv(METRICS / "main.csv").set_index("detector")
    summary = json.loads((OUT / "analysis_summary.json").read_text(encoding="utf-8")) if (OUT / "analysis_summary.json").exists() else {}
    pairs = pd.read_csv(ROOT / "data" / "processed" / "hc3_pairs.csv")
    out = []

    def macro(name: str, value) -> None:
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    macro("TestPairs", int(summary.get("test_pairs_main", 0)))
    macro("TrainPairs", int((pairs.split == "train").sum()))
    macro("DevPairs", int((pairs.split == "dev").sum()))
    macro("PoolPairs", int((pairs.split == "pool").sum()))
    macro("TotalQuestions", len(pairs))
    macro("TotalCost", f"{usage_table().cost_cny.sum():.2f}")
    fusion_row = pd.read_csv(METRICS / "fusion.csv").iloc[0] if (METRICS / "fusion.csv").exists() else None
    if fusion_row is not None:
        macro("AurocFusion", num(fusion_row.auroc, 3))
        macro("TprFiveFusion", pct(fusion_row.tpr5))
    # 规避矩阵与跨生成器表的宏：\Flag{检测器}{手段}、\FlagFpr{检测器}{手段}（人类为主的混合文本）、\XAuroc{检测器}{生成器}
    if (METRICS / "evasion.csv").exists():
        ev = pd.read_csv(METRICS / "evasion.csv")
        for r in ev.itertuples():
            if r.variant in VARIANT_LABEL:
                vkey = VARIANT_KEY[r.variant]
                macro(f"Flag{camel(r.detector)}{vkey}", pct(r.flag_rate))
                macro(f"Shift{camel(r.detector)}{vkey}", f"{r.shift:+.2f}" if not pd.isna(r.shift) else "--")
    if (METRICS / "defense.csv").exists():
        df_ = pd.read_csv(METRICS / "defense.csv")
        for r in df_[df_.variant == "e5_homoglyph"].itertuples():
            gen = "QwenThirtySix" if r.generator == config.MAIN else "Human"
            macro(f"FlagDef{camel(r.detector)}{gen}", pct(r.flag_defended, 0))
    if (METRICS / "evasion.csv").exists():
        ev_ = pd.read_csv(METRICS / "evasion.csv")
        for r in ev_[ev_.variant == "base"].itertuples():
            if pd.notna(r.flag_human):
                macro(f"FprHuman{camel(r.detector)}", pct(r.flag_human, 0))
    if (METRICS / "evasion_cost.csv").exists():
        ec = pd.read_csv(METRICS / "evasion_cost.csv")
        for r in ec[ec.generator == config.MAIN].itertuples():
            macro(f"Sim{VARIANT_KEY[r.variant]}", num(r.similarity))
            macro(f"Len{VARIANT_KEY[r.variant]}", pct(r.len_ratio - 1, 0))
    if (METRICS / "cross_generator.csv").exists():
        cr = pd.read_csv(METRICS / "cross_generator.csv")
        for r in cr.itertuples():
            macro(f"XAuroc{camel(r.detector)}{GEN_KEY[r.generator]}", num(r.auroc))
            macro(f"XTpr{camel(r.detector)}{GEN_KEY[r.generator]}", pct(r.tpr5))
    for det in main.index:
        key = camel(det)
        macro(f"Auroc{key}", num(main.loc[det, "auroc"], 3))
        macro(f"Auroc{key}CIlo", num(main.loc[det, "ci_lo"], 3))
        macro(f"Auroc{key}CIhi", num(main.loc[det, "ci_hi"], 3))
        macro(f"TprFive{key}", pct(main.loc[det, "tpr5"]))
        macro(f"TprOne{key}", pct(main.loc[det, "tpr1"]))
        if "auroc_corr" in main.columns and pd.notna(main.loc[det].get("auroc_corr")):
            macro(f"AurocCorr{key}", num(main.loc[det, "auroc_corr"], 3))
            macro(f"TprFiveCorr{key}", pct(main.loc[det, "tpr5_corr"]))
    wide = pd.read_csv(METRICS / "scores_all.csv")
    scope = wide[(wide.split == "test") & (wide.variant == "base") & wide.generator.isin([config.MAIN, "human"])]
    if "ppl_bits" in scope and scope.ppl_bits.notna().any():
        macro("PplHuman", num(scope[scope.generator == "human"].ppl_bits.mean(), 2))
        macro("PplAi", num(scope[scope.generator == config.MAIN].ppl_bits.mean(), 2))
    if (METRICS / "base_rate.csv").exists():
        br = pd.read_csv(METRICS / "base_rate.csv")
        for det in ("ngram_svm", "style_lr", "embed_lr", "judge9b", "dna_ngram"):
            for prev, tag in ((0.05, "Five"), (0.10, "Ten"), (0.20, "Twenty"), (0.50, "Fifty")):
                rows_ = br[(br.detector == det) & (br.prevalence == prev)]
                if len(rows_):
                    macro(f"Ppv{camel(det)}{tag}", pct(rows_.ppv.iloc[0], 0))
    fmt = summary.get("format_only", {}).get(config.MAIN, {})
    if fmt:
        macro("MarkdownRateAi", pct(fmt.get("ai_markdown_rate")))
    for name in ("minizh_a", "minizh_b"):
        path = OUT / "lm" / f"{name}_meta.json"
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            key = "LmA" if name.endswith("a") else "LmB"
            macro(f"{key}Params", f"{m['params'] / 1e6:.2f}")
            macro(f"{key}Bits", f"{m['bits_per_char']:.2f}")
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "macros.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    data_table()
    main_table()
    cross_table()
    evasion_table()
    defense_table()
    base_rate_table()
    cost_table()
    watermark_table()
    style_table()
    lm_table()
    macros()
    print("tables:", sorted(p.stem for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
