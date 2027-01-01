"""附录素材：提示词全文、工具与流程的示例输出（真实运行结果）、数据字段表、补充表格。

用法：python -m src.report_appendix
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from src import config, evaluate, generate
from src.evade import DEAI, PARA, STYLE_TMPL, TO_EN, TO_ZH
from src.judge import JUDGE_PROMPT
from src.texts import OUT, TEXTS
from src.train_lm import CONFIG
from src.watermark import PARAPHRASE

ROOT = config.ROOT
REPORT = ROOT / "report"
TAB = REPORT / "tables"


def wrap(line: str, width: int = 58) -> list[str]:
    """按显示宽度折行（中文算 2 列），优先在空格处断开，给 verbatim 用，避免超出页面。"""
    import unicodedata
    wide = lambda ch: 2 if unicodedata.east_asian_width(ch) in "WFA" else 1  # noqa: E731
    out, cur, cur_w, last_space = [], "", 0, -1
    for ch in line:
        if cur_w + wide(ch) > width:
            if last_space > 0:
                out.append(cur[:last_space])
                cur, cur_w = cur[last_space:].lstrip(), sum(wide(c) for c in cur[last_space:].lstrip())
            else:
                out.append(cur)
                cur, cur_w = "", 0
            last_space = -1
        if ch == " " and cur:
            last_space = len(cur)
        cur += ch
        cur_w += wide(ch)
    out.append(cur)
    return out


def write_text(name: str, text: str) -> None:
    (REPORT / name).write_text("\n".join(piece for line in text.split("\n") for piece in wrap(line)) + "\n", encoding="utf-8")


def prompts() -> None:
    question = "高血压患者在饮食上应该注意什么？"
    messages = generate.build_prompt(question, 230)
    gen = "【生成 AI 样本的提示词】\n" + "\n".join(f"[{m['role']}] {m['content']}" for m in messages)
    judge = "【LLM 判别的提示词（温度 0，解析第一个整数）】\n" + JUDGE_PROMPT.format(text="（待判断的纯文本）")
    rewrites = ("【改写类规避手段的提示词（温度 0.8）】\n"
                f"[e1_para 通用同义改写] {PARA}\n\n（待改写文本）\n\n"
                f"[e2_deai / e2_deai9b “去 AI 味”提示词改写] {DEAI}\n\n（待改写文本）\n\n"
                f"[e3_style 风格迁移] {STYLE_TMPL.format(n=200, q1='（train 划分中的示例问题一）', a1='（该题的人类回答）', q2='（示例问题二）', a2='（该题的人类回答）', q='（test 集的问题）')}\n\n"
                f"[e6_roundtrip 回译，第一步] {TO_EN}\n\n（待回译文本）\n\n[第二步] {TO_ZH}\n\n（英文译文）\n\n"
                f"[水印实验的模型改写] {PARAPHRASE}\n\n（MiniZH 生成的水印文本）")
    write_text("prompt_generate.txt", gen + "\n\n" + judge)
    write_text("prompt_rewrite.txt", rewrites)


def run_capture(args: list[str]) -> str:
    result = subprocess.run([sys.executable, "-W", "ignore", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return "\n".join(line for line in result.stdout.splitlines() if "Loading weights" not in line)


def demos() -> None:
    ai = "docs/examples/ai_sample.txt"
    if (ROOT / ai).exists() and (OUT / "metrics" / "fusion_model.json").exists():
        write_text("tool_demo.txt", "$ python -m src.tool.diagnose " + ai + "\n" + run_capture(["-m", "src.tool.diagnose", ai]))
        out = run_capture(["-m", "src.workflow", ai, "--prevalence", "0.2"])
        try:
            report = json.loads(out[out.index("{"):])
            report.pop("most_suspicious_segments", None)
            report = {k: (v if k != "detector_scores" else v) for k, v in report.items()}
            lines = ["$ python -m src.workflow " + ai + " --prevalence 0.2", json.dumps(report, ensure_ascii=False, indent=2)]
        except ValueError:
            lines = [out]
        write_text("workflow_demo.txt", "\n".join(lines))


def tables() -> None:
    fields = [("tid", "唯一标识：题号:生成器:手段"), ("qid", "HC3 题号（Q00001 起）"), ("split", "train / dev / test / pool"), ("domain", "HC3 领域"),
              ("generator", "human、qwen36、qwen9b、glmz1、gpt2023"), ("variant", "base 或规避手段代号（表 4）"),
              ("text", "原始文本"), ("plain", "去 Markdown 后的纯文本（检测器默认输入）"), ("defended", "plain 再做 NFKC + 去零宽字符"),
              ("label", "human / ai / mixed")]
    body = "\\begin{tabular}{@{}lp{11.5cm}@{}}\n\\toprule 字段 & 含义 \\\\\n\\midrule\n" + "\n".join(f"\\texttt{{{a}}} & {b} \\\\" for a, b in fields) + "\n\\bottomrule\n\\end{tabular}"
    (TAB / "fields.tex").write_text(body, encoding="utf-8")
    path = OUT / "metrics" / "mcnemar.csv"
    if path.exists():
        d = pd.read_csv(path)
        sig = d[d.p < 0.05].sort_values("p")
        rows = [f"{evaluate.SHORT.get(r.a, r.a)} vs {evaluate.SHORT.get(r.b, r.b)} & {r.a_only} & {r.b_only} & {'<0.001' if r.p < 0.001 else f'{r.p:.3f}'} \\\\" for r in sig.itertuples()]
        body = ("\\begin{tabular}{@{}lrrr@{}}\n\\toprule 检测器对（FPR = 5\\% 阈值下的判定） & 仅前者对 & 仅后者对 & $p$ \\\\\n\\midrule\n" + "\n".join(rows)
                + "\n\\bottomrule\n\\end{tabular}")
        (TAB / "mcnemar.tex").write_text(body, encoding="utf-8")
    path = OUT / "metrics" / "agreement.csv"
    if path.exists():
        d = pd.read_csv(path, index_col=0)
        names = list(d.columns)
        rows = [f"{evaluate.SHORT.get(n, n)} & " + " & ".join("—" if a == b else f"{d.loc[a, b]:.2f}" for b in names for a in [n]) + " \\\\" for n in names]
        head = " & ".join(evaluate.SHORT.get(n, n) for n in names)
        body = ("\\begin{tabular}{@{}l" + "r" * len(names) + "@{}}\n\\toprule & " + head + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
        (TAB / "agreement.tex").write_text(body, encoding="utf-8")
    path = OUT / "metrics" / "evasion_cost.csv"
    if path.exists():
        d = pd.read_csv(path)
        d = d[d.generator == config.MAIN]
        rows = []
        for r in d.itertuples():
            label = evaluate.VARIANT_LABEL.get(r.variant, r.variant).replace("%", "\\%")      # % 在 LaTeX 里是注释符
            rows.append(f"{label} & {r.similarity:.2f} & {r.len_ratio:.2f} \\\\")
        body = ("\\begin{tabular}{@{}lrr@{}}\n\\toprule 规避手段（作用于 AI 文本） & 与原文相似度 & 长度比 \\\\\n\\midrule\n" + "\n".join(rows)
                + "\n\\bottomrule\n\\end{tabular}")
        (TAB / "evasion_cost.tex").write_text(body, encoding="utf-8")


def error_examples() -> None:
    """误报与漏报的实例：test 上主生成器 vs 人类，取 n-gram 检测器（FPR=5% 阈值）与 LLM 判别器的判定。"""
    main_path = OUT / "metrics" / "main.csv"
    if not main_path.exists():
        return
    main = pd.read_csv(main_path).set_index("detector")
    texts = pd.read_csv(TEXTS)
    test = texts[(texts.split == "test") & (texts.variant == "base") & texts.generator.isin([config.MAIN, "human"])]
    scores = pd.read_csv(OUT / "scores" / "ngram_svm.csv").set_index("tid").score
    test = test.assign(score=test.tid.map(scores))
    thr = float(main.loc["ngram_svm", "thr5"])
    fp = test[(test.generator == "human") & (test.score >= thr)].sort_values("score", ascending=False)
    fn = test[(test.generator == config.MAIN) & (test.score < thr)].sort_values("score")
    judge = pd.read_csv(OUT / "scores" / "judge9b.csv").set_index("tid").score if (OUT / "scores" / "judge9b.csv").exists() else None
    if judge is not None:
        test = test.assign(judge=test.tid.map(judge))
        fn_all = test[(test.generator == config.MAIN) & (test.judge < 0.5)].sort_values("judge")
    else:
        fn_all = fn

    def cell(frame, n=3, width=70):
        rows = []
        for r in frame.head(n).itertuples():
            excerpt = r.plain[:width].replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#") + ("…" if len(r.plain) > width else "")
            rows.append(f"{evaluate.DOMAIN.get(r.domain, r.domain)} & {len(r.plain)} & {r.score:+.2f} & {excerpt} \\\\")
        return "\n".join(rows)
    body = ("\\begin{tabular}{@{}lrr>{\\raggedright\\arraybackslash}p{9.4cm}@{}}\n\\toprule 领域 & 字数 & 分数 & 开头片段 \\\\\n\\midrule\n"
            "\\multicolumn{4}{l}{\\textit{被误判为 AI 的人类回答（误报）}} \\\\\n" + cell(fp) + "\n\\midrule\n"
            "\\multicolumn{4}{l}{\\textit{未被检出的 AI 回答（漏报）}} \\\\\n" + cell(fn) + "\n\\bottomrule\n\\end{tabular}")
    (TAB / "error_examples.tex").write_text(body, encoding="utf-8")
    (OUT / "metrics" / "false_positives.csv").write_text(fp[["tid", "qid", "domain", "score", "plain"]].to_csv(index=False), encoding="utf-8")
    (OUT / "metrics" / "false_negatives.csv").write_text(fn_all[["tid", "qid", "domain", "score", "plain"]].to_csv(index=False), encoding="utf-8")


def main() -> None:
    prompts()
    demos()
    tables()
    error_examples()
    print("appendix materials written")


if __name__ == "__main__":
    main()
