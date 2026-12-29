"""附录用的长表与清单：完整技能词表、按技能的评估指标、提示词全文（由代码生成，避免与源码不一致）。"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import pandas as pd

from src import report_tables as rt
from src.extract_llm import SYSTEM_PROMPT, build_prompt
from src.hybrid_verify import SYSTEM_PROMPT as HYBRID_SYSTEM_PROMPT, build_prompt as hybrid_prompt, evidence
from src.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"


def taxonomy_full() -> None:
    t = load_taxonomy()
    rows = []
    for s in t.skills:
        hints = "、".join(s.aliases[:6]) + ("……" if len(s.aliases) > 6 else "")
        rows.append(f"{rt.tex(t.categories[s.category])} & \\texttt{{{rt.tex(s.id)}}} & {rt.tex(s.name)} & {rt.tex(hints)} \\\\")
    body = ("\\begingroup\\zihao{-5}\n\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{1.9cm}>{\\raggedright\\arraybackslash}p{3.7cm}"
            ">{\\raggedright\\arraybackslash}p{4.1cm}>{\\raggedright\\arraybackslash}p{4.4cm}@{}}\n\\toprule 类别 & id & 技能名称 & 触发词示例 \\\\\n\\midrule\n\\endfirsthead\n"
            "\\toprule 类别 & id & 技能名称 & 触发词示例 \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
            + "\n".join(rows) + "\n\\end{longtable}\n\\endgroup")
    rt.write(body, "taxonomy_full")


def per_skill(n: int = 25) -> None:
    p = pd.read_csv(OUT / "per_skill_metrics.csv")
    top = p[p.system == "qwen27b_hints"].sort_values(["gold_n", "f1"], ascending=False).head(n)
    regex = p[p.system == "regex"].set_index("skill")
    rows = [f"{rt.name(r.name)} & {int(r.gold_n)} & {pct(regex.loc[r.skill, 'f1'])} & {pct(r.f1)} & {pct(r.recall)} & {pct(r.precision)} \\\\"
            for r in top.itertuples()]
    rt.write("\\begin{longtable}{@{}lrrrrr@{}}\n\\toprule 技能 & 金标准数 & 正则 F1 & 模型 F1 & 模型召回率 & 模型精确率 \\\\ \\midrule\n\\endfirsthead\n"
             "\\toprule 技能 & 金标准数 & 正则 F1 & 模型 F1 & 模型召回率 & 模型精确率 \\\\ \\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
             + "\n".join(rows) + "\n\\end{longtable}", "per_skill")


def pct(x: float) -> str:
    return f"{x * 100:.0f}\\%"


def wrap(line: str, width: int = 70) -> list[str]:
    """按显示宽度折行（中文算 2 列），优先在空格处断开。"""
    out, cur, cur_w, last_space = [], "", 0, -1
    for ch in line:
        w = 2 if unicodedata.east_asian_width(ch) in "WFA" else 1
        if cur_w + w > width:
            if last_space > 0:
                out.append(cur[:last_space])
                cur, cur_w = cur[last_space:].lstrip(), sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in cur[last_space:].lstrip())
            else:
                out.append(cur)
                cur, cur_w = "", 0
            last_space = -1
        if ch == " " and cur:
            last_space = len(cur)
        cur += ch
        cur_w += w
    out.append(cur)
    return out


def prompt_listing() -> None:
    """主实验提示词全文；技能清单只保留前几行，其余以省略行代替；长行按显示宽度折行以适应页面。"""
    full = build_prompt("校招", "（此处为脱敏后的 JD 正文，最长 3000 字）", load_taxonomy(), with_hints=True)
    lines = full.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("【网络基础与网络工程】"))
    end = next(i for i, l in enumerate(lines) if l.startswith("输出格式"))
    lines = lines[: start + 4] + [f"……（技能清单共 {len(load_taxonomy().skills)} 项，此处省略）……"] + lines[end:]
    lines = [piece for l in lines for piece in wrap(l)]
    text = "【system】\n" + "\n".join(wrap(SYSTEM_PROMPT)) + "\n\n【user】\n" + "\n".join(lines) + "\n"
    (ROOT / "report" / "prompt.txt").write_text(text, encoding="utf-8")


def hybrid_prompt_listing(jd_id: str = "JD0003") -> None:
    """“规则召回 + 逐项判定”的提示词：用一条较短的 JD 做例子，技能清单只保留前几行。"""
    taxonomy = load_taxonomy()
    row = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv").set_index("jd_id").loc[jd_id]
    candidates = {sid: evidence(taxonomy.by_id[sid], row["text"]) for sid in taxonomy.match(row["text"])}
    lines = hybrid_prompt(row["recruit_type"], row["text"], candidates, taxonomy).split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("【技能词表】"))
    end = next(i for i, line in enumerate(lines) if line.startswith("【候选技能】"))
    lines = lines[: start + 4] + [f"……（技能清单共 {len(taxonomy.skills)} 项，此处省略）……"] + lines[end:]
    text = "【system】\n" + "\n".join(wrap(HYBRID_SYSTEM_PROMPT)) + "\n\n【user】\n" + "\n".join(piece for line in lines for piece in wrap(line)) + "\n"
    (ROOT / "report" / "hybrid_prompt.txt").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成附录")
    parser.add_argument("--skip-prompt", action="store_true")
    args = parser.parse_args()
    taxonomy_full(); per_skill()
    if not args.skip_prompt:
        prompt_listing(); hybrid_prompt_listing()
    print("appendix tables written; prompt chars:", len((ROOT / "report" / "prompt.txt").read_text(encoding="utf-8"))
          if not args.skip_prompt else "-")


if __name__ == "__main__":
    main()
