"""把 data/outputs 下的统计结果转成 LaTeX 表格（booktabs），写到 report/tables/*.tex。
表格环境、标题和标签写在报告正文里，这里只生成 tabular 内容。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.extract_llm import ROLES
from src.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
ANA = OUT / "analysis"
TAB = ROOT / "report" / "tables"
LABEL = {"regex": "正则基线", "qwen27b_hints": "27B 单次抽取（主实验）", "qwen27b_nohints": "27B，无触发词示例",
         "qwen27b_structured": "27B，结构化输出", "qwen27b_recall": "27B，加完整性要求",
         "qwen9b_hints": "9B 单次抽取", "hybrid_union": "正则 $\\cup$ 27B", "hybrid_intersect": "正则 $\\cap$ 27B",
         "qwen27b_thinking": "27B，思考模式", "hybrid9b": "9B 判定式 + 补充",
         "hybrid9b_keeponly": "9B 判定式（不补充）", "hybrid27b": "27B 判定式 + 补充",
         "hybrid27b_keeponly": "27B 判定式（不补充）", "hybrid9b_json_v0": "9B 判定式，JSON 输出格式（弃用）"}   # “判定式”即规则召回 + 模型逐项判定
# 硅基流动官网公布的价格（元 / 百万 token，2026-12-29 查询），仅用于估算
PRICE = {"Qwen/Qwen3.5-27B": (0.60, 4.80), "Qwen/Qwen3.5-9B": (0.50, 4.00)}
ROLE_SHORT = {"安全攻防研究": "攻防研究", "安全研发": "安全研发", "安全运营服务": "安全运营", "安全管理合规": "管理合规",
              "网络工程": "网络工程", "运维/技术支持": "运维/支持", "其他": "其他"}
SHORT = {"大模型应用开发（RAG/Agent/提示工程/AI 工具）": "大模型应用开发", "自动化运维、CI/CD 与 IaC": "自动化运维/CI/CD",
         "高可用、容灾与性能优化": "高可用/性能优化", "DNS/DHCP/VPN/负载均衡等网络服务": "DNS/VPN/负载均衡",
         "网络安全等级保护（等保）": "等保", "终端/主机安全（EDR 等）": "终端/主机安全", "代码审计与软件成分分析": "代码审计/SCA",
         "工控/物联网/车联网/移动端安全": "工控/移动端安全", "网络规划设计、组网与实施": "网络规划与实施",
         "漏洞扫描、验证与安全加固": "漏洞扫描与加固", "安全开发与安全架构（SDL/DevSecOps）": "安全开发/DevSecOps",
         "办公软件（Office 等）": "办公软件", "学习能力、责任心与抗压": "学习/责任心/抗压"}


def tex(value) -> str:
    s = str(value)
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
            .replace("_", "\\_").replace("CI/CD", "CI/CD"))


def name(n: str) -> str:
    return tex(SHORT.get(n, n))


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}\\%"


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


SIZE = "\\begingroup\\zihao{6}\\setlength{\\tabcolsep}{3pt}\n"   # 表格统一用小一号字、窄列距


def write(table: str, filename: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{filename}.tex").write_text(SIZE + table.strip() + "\n\\endgroup\n", encoding="utf-8")


def funnel() -> None:
    c = json.loads((ROOT / "data" / "processed" / "cleaning_report.json").read_text(encoding="utf-8"))
    reasons = c["excluded_by_reason"]
    rows = [("采集到的原始记录", f"{c['raw_records']:,}", "牛客 %d 条、腾讯 %d 条" % (c["by_source_raw"]["nowcoder"], c["by_source_raw"]["tencent"])),
            ("规范化后精确去重", f"{c['after_exact_dedup']:,}", "标题、公司、正文完全相同的只保留一条"),
            ("MinHash 近似去重", f"{c['after_dedup']:,}", f"剔除 {c['near_duplicates_removed']} 条近似重复（Jaccard $\\geq$ 0.8）"),
            ("规则判定与网工/网安相关", f"{c['after_relevance']:,}", "标题词表 + 正文证据计分；剔除：网工/网安证据不足 %d、产品/销售/职能类 %d、非 IT 安全 %d"
             % (reasons.get("网工/网安证据不足", 0), reasons.get("产品/销售/采购/职能类岗位", 0), reasons.get("非 IT 安全岗位", 0))),
            ("人工复核剔除后（最终语料）", f"{c['corpus']}", f"剔除 {c['manual_excluded']} 条规则误判（功能安全、风控算法、大模型售后等）")]
    write("\\begin{tabular}{lrp{7.2cm}}\n\\toprule 步骤 & 记录数 & 说明 \\\\ \\midrule\n" +
          "\n".join(f"{a} & {b} & {d} \\\\" for a, b, d in rows) + "\n\\bottomrule\n\\end{tabular}", "funnel")


def corpus() -> None:
    c = json.loads((ROOT / "data" / "processed" / "cleaning_report.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv")
    ct = pd.crosstab(df.source, df.recruit_type).reindex(columns=["校招", "实习", "社招"], fill_value=0)
    fam = df.scope_family.value_counts()
    city = df.city.fillna("未标注").value_counts().head(5)
    rows = [("来源", "；".join(f"{k} {v}" for k, v in df.source.value_counts().items())),
            ("招聘类型", "；".join(f"{k} {v}" for k, v in df.recruit_type.value_counts().items())),
            ("按来源细分", "；".join(f"{s}：校招 {r['校招']}、实习 {r['实习']}、社招 {r['社招']}" for s, r in ct.iterrows())),
            ("相关性家族", "；".join(f"{k} {v}" for k, v in fam.items())),
            ("公司数（化名去重）", str(df.company_alias.nunique())),
            ("城市（前 5）", "；".join(f"{k} {v}" for k, v in city.items())),
            ("正文长度", f"中位数 {int(df.text_len.median())} 字，最短 {df.text_len.min()}，最长 {df.text_len.max()}"),
            ("命中脱敏规则的记录", f"{c['jd_with_pii']} 条（规则覆盖手机、邮箱、微信号、QQ、身份证号等）")]
    write("\\begin{tabular}{ll}\n\\toprule 项目 & 取值 \\\\ \\midrule\n" + "\n".join(f"{a} & {b} \\\\" for a, b in rows) +
          "\n\\bottomrule\n\\end{tabular}", "corpus")


def taxonomy() -> None:
    t = load_taxonomy()
    rows = [(t.categories[c], str(sum(1 for s in t.skills if s.category == c)),
             str(sum(len(s.aliases) for s in t.skills if s.category == c))) for c in t.categories]
    rows.append(("合计", str(len(t.skills)), str(sum(len(s.aliases) for s in t.skills))))
    write("\\begin{tabular}{lrr}\n\\toprule 类别 & 技能数 & 触发词数 \\\\ \\midrule\n" +
          "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in rows) + "\n\\bottomrule\n\\end{tabular}", "taxonomy")


def summary_table(systems: list[str], filename: str) -> None:
    s = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    ci = pd.read_csv(OUT / "metrics_bootstrap_ci.csv").set_index("system")
    rows = []
    for sysname in systems:
        if sysname not in s.index:
            continue
        r, c = s.loc[sysname], ci.loc[sysname]
        rows.append(f"{LABEL[sysname]} & {pct(r.precision)} [{pct(c.precision_lo)}, {pct(c.precision_hi)}] & "
                    f"{pct(r.recall)} [{pct(c.recall_lo)}, {pct(c.recall_hi)}] & {pct(r.f1)} [{pct(c.f1_lo)}, {pct(c.f1_hi)}] & "
                    f"{pct(r.macro_f1)} & {pct(r.exact_set_match)} \\\\")
    write("\\begin{tabular}{lccccc}\n\\toprule 系统 & 精确率 & 召回率 & 微平均 F1 & 宏平均 F1 & 完全正确率 \\\\\n\\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", filename)


def field_table(systems: list[str]) -> None:
    s = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    rows = [f"{LABEL[k]} & {pct(s.loc[k, 'role_acc'])} & {pct(s.loc[k, 'role_macro_f1'])} & {pct(s.loc[k, 'education_acc'])} & "
            f"{pct(s.loc[k, 'education_macro_f1'])} & {pct(s.loc[k, 'exp_class_acc'])} & {pct(s.loc[k, 'exp_class_macro_f1'])} & "
            f"{int(s.loc[k, 'jds_parse_failed'])} \\\\"
            for k in systems if k in s.index]
    write("\\begin{tabular}{lccccccc}\n\\toprule & \\multicolumn{2}{c}{岗位类别（7 类）} & \\multicolumn{2}{c}{学历要求（6 类）} & "
          "\\multicolumn{2}{c}{经验要求（6 类）} & \\\\\n系统 & 准确率 & 宏 F1 & 准确率 & 宏 F1 & 准确率 & 宏 F1 & 解析失败 \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", "fields")


def variants() -> None:
    s = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    order = ["qwen27b_hints", "qwen27b_nohints", "qwen27b_structured", "qwen27b_recall", "qwen9b_hints"]
    rows = []
    for k in order:
        if k not in s.index:
            continue
        r = s.loc[k]
        rows.append(f"{LABEL[k]} & {pct(r.precision)} & {pct(r.recall)} & {pct(r.f1)} & {pct(r.role_acc)} & "
                    f"{int(r.invalid_skill_mentions)} & {r.skills_per_jd_pred:.1f} & {r.latency_s_mean:.1f} \\\\")
    write("\\begin{tabular}{lccccccc}\n\\toprule 设置 & 精确率 & 召回率 & F1 & 岗位类别准确率 & 词表外技能提及 & 平均技能数/条 & 平均时延/s \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", "variants")


def strata() -> None:
    d = pd.read_csv(OUT / "metrics_by_stratum.csv")
    rows = []
    for dim, title in (("recruit_type", "招聘类型"), ("scope_family", "相关性家族"), ("source", "来源")):
        for value in [v for v in d[d.dimension == dim].value.unique()]:
            line = f"{title if value == d[d.dimension == dim].value.iloc[0] else ''} & {tex(value)} & {int(d[(d.dimension == dim) & (d.value == value)].n_jds.iloc[0])}"
            for sysname in ("regex", "qwen27b_hints"):
                r = d[(d.dimension == dim) & (d.value == value) & (d.system == sysname)].iloc[0]
                line += f" & {pct(r.precision)} & {pct(r.recall)} & {pct(r.f1)}"
            rows.append(line + " \\\\")
        rows.append("\\midrule")
    write("\\begin{tabular}{llrcccccc}\n\\toprule & & & \\multicolumn{3}{c}{正则基线} & \\multicolumn{3}{c}{Qwen3.5-27B} \\\\ "
          "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9} 维度 & 取值 & JD 数 & 精确率 & 召回率 & F1 & 精确率 & 召回率 & F1 \\\\ \\midrule\n" +
          "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}", "strata")


HYBRID_ORDER = ["regex", "qwen9b_hints", "hybrid9b_keeponly", "hybrid9b", "qwen27b_hints", "hybrid27b_keeponly", "hybrid27b"]


def hybrid_table(filename: str, systems=None) -> None:
    """规则召回 + 模型逐项判定：精确率、召回率、F1 及相对正则基线的配对差值。"""
    s = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    ci = pd.read_csv(OUT / "metrics_bootstrap_ci.csv").set_index("system")
    rows = []
    for sysname in systems or HYBRID_ORDER:
        if sysname not in s.index:
            continue
        r, c = s.loc[sysname], ci.loc[sysname]
        diff = "—" if sysname == "regex" else f"${c.f1_diff_mean * 100:+.1f}$ [{c.f1_diff_lo * 100:.1f}, {c.f1_diff_hi * 100:.1f}]"
        tokens = f"{r.prompt_tokens_total / r.n_jds:,.0f}" if pd.notna(r.prompt_tokens_total) else "—"
        latency = f"{r.latency_s_mean:.1f}" if pd.notna(r.latency_s_mean) else "—"
        rows.append(f"{LABEL[sysname]} & {pct(r.precision)} & {pct(r.recall)} & {pct(r.f1)} [{pct(c.f1_lo)}, {pct(c.f1_hi)}] & "
                    f"{diff} & {tokens} & {latency} \\\\")
    write("\\begin{tabular}{lcccccc}\n\\toprule 系统 & 精确率 & 召回率 & 微平均 F1 [95\\% 区间] & "
          "相对正则的 F1 差值 [95\\% 区间] & 平均输入 token/条 & 平均时延/s \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", filename)


def top_skills(n: int = 15) -> None:
    f = pd.read_csv(ANA / "skill_frequency.csv")
    tech = f[~f.category.isin(["cert", "soft"])].head(n)
    soft = f[f.category == "soft"].head(4)
    cert = f[f.category == "cert"].head(5)
    lines = []
    for group, title in ((tech, "技术技能"), (soft, "通用素养"), (cert, "证书")):
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for i, r in enumerate(group.itertuples(), start=1):
            lines.append(f"{i} & {name(r.name)} & {r.n_jds} & {pct(r.share)} \\\\")
    write("\\begin{tabular}{rlrr}\n\\toprule 序号 & 技能 & JD 数 & 占比 \\\\ \\midrule\n" + "\n".join(lines) +
          "\n\\bottomrule\n\\end{tabular}", "top_skills")


def role_skills(n: int = 6) -> None:
    """每个岗位类别里最常见的技能。"""
    f = pd.read_csv(ANA / "skill_frequency.csv")
    size = pd.read_csv(ANA / "role_by_recruit_type.csv").set_index("role")["total"]
    tech = f[~f.category.isin(["cert", "soft"])].to_dict("records")
    lines = []
    for role in ROLES[:-1]:
        if role not in size.index:
            continue
        top = sorted(tech, key=lambda r: -r[f"n_{role}"])[:n]
        lines.append(f"{ROLE_SHORT[role]}（{int(size[role])}） & " + "、".join(
            f"{name(r['name'])} {pct(r[f'n_{role}'] / size[role], 0)}" for r in top if r[f"n_{role}"]) + r" \\")
    write("\\begin{tabular}{lp{12cm}}\n\\toprule 岗位类别 & 出现频率最高的技术技能 \\\\ \\midrule\n" + "\n".join(lines) +
          "\n\\bottomrule\n\\end{tabular}", "role_skills")


def communities() -> None:
    t = load_taxonomy()
    c = pd.read_csv(ANA / "communities.csv")
    rows = []
    for r in c.to_dict("records"):
        members = "、".join(SHORT.get(t.by_id[sid].name, t.by_id[sid].name) for sid in r["member_ids"].split(","))
        rows.append(f"{r['community'] + 1} & {int(r['size'])} & {members} & {int(r['n_jds_touching'])} & {tex(r['top_roles'])} \\\\")
    write("\\begin{tabular}{@{}crp{7.2cm}rp{3.0cm}@{}}\n\\toprule 社区 & 技能数 & 成员 & 涉及 JD 数 & 主要岗位类别 \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", "communities")


def _km_item(item: str) -> str:
    """kmeans_profile 里的 '技能名(31%)' → '技能名 31\\%'。"""
    skill, share = item.rsplit("(", 1)
    return f"{name(skill)} {tex(share.rstrip(')'))}"


def kmeans() -> None:
    sel = pd.read_csv(ANA / "kmeans_selection.csv")
    prof = pd.read_csv(ANA / "kmeans_profile.csv")
    lines = [f"{int(r.k)} & {int(r.inertia)} & {r.silhouette:.3f}" + (" \\\\ \\midrule" if int(r.k) == sel.k.max() else " \\\\")
             for r in sel.itertuples()]
    write("\\begin{tabular}{rrr}\n\\toprule $k$ & 簇内平方和 & 轮廓系数 \\\\ \\midrule\n" + "\n".join(lines) +
          "\n\\bottomrule\n\\end{tabular}", "kmeans_selection")
    rows = []
    for r in prof.sort_values("cluster").itertuples():
        skills = "、".join(_km_item(p) for p in r.top_skills.split("｜") if p)
        rows.append(f"{r.cluster + 1} & {r.n_jds} & {skills} & {tex(r.top_roles)} & {r.mean_skills:.1f} \\\\")
    write("\\begin{tabular}{rlp{6.4cm}p{3.4cm}r}\n\\toprule 簇 & JD 数 & 代表技能（簇内出现比例） & 岗位类别构成 & 平均技能数 \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", "kmeans_profile")


def ai_mentions() -> None:
    a = pd.read_csv(ANA / "ai_mentions.csv").set_index("pattern")
    src = pd.read_csv(ANA / "ai_mentions_by_source.csv").set_index("source")
    rows = []
    for p in a.index:
        r = a.loc[p]
        rows.append(f"{tex(p.replace('（以上任一）', ''))} & {int(r.n_jds)} & {pct(r.share)} & {pct(r['share_校招'])} & {pct(r['share_实习'])} & "
                    f"{pct(r['share_社招'])} & {pct(src.loc['nowcoder', p])} & {pct(src.loc['tencent', p])} \\\\")
    write("\\begin{tabular}{lrrrrrrr}\n\\toprule 表述类别 & JD 数 & 总体 & 校招 & 实习 & 社招 & 牛客 & 腾讯 \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", "ai_mentions")


def errors() -> None:
    e = pd.read_csv(OUT / "error_summary.csv")
    rows = []
    for sysname in ("qwen27b_hints", "regex"):
        for kind, title in (("FN", "漏抽"), ("FP", "误抽")):
            sub = e[(e.system == sysname) & (e.error_type == kind)]
            first = LABEL[sysname].replace("$\\cup$", "∪").replace("$\\cap$", "∩")
            rows.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{first}：{title} {int(sub.n.sum())} 条}}}} \\\\")
            rows += [f" & {tex(r.category)} & {int(r.n)} & {pct(r.share, 0)} \\\\" for r in sub.itertuples()]
    write("\\begin{tabular}{llrr}\n\\toprule 系统 & 误差类别 & 条数 & 占比 \\\\ \\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}", "errors")


def pipeline_table() -> None:
    """全量语料上，各抽取方案的统计结果与主实验的一致程度。"""
    a = pd.read_csv(ANA / "pipeline_agreement.csv").set_index("pipeline")
    rows = []
    for key in ("qwen27b_hints", "regex", "qwen9b_hints", "hybrid9b_keeponly", "hybrid27b_keeponly"):
        if key not in a.index:
            continue
        r = a.loc[key]
        cell = lambda name: "—" if pd.isna(r.get(name)) else f"{r[name]:.3f}"
        roles = "—" if pd.isna(r.get("role_agreement_vs_main")) else f"{r['role_agreement_vs_main'] * 100:.1f}\\%"
        overlap = "—" if pd.isna(r.get("top15_overlap_vs_main")) else f"{int(r['top15_overlap_vs_main'])} / 15"
        rows.append(f"{LABEL[key]} & {r.skills_per_jd:.1f} & {cell('spearman_vs_main')} & {overlap} & {cell('mean_jaccard_vs_main')} & "
                    f"{roles} & {int(r.ai_security_jds)} \\\\")
    write("\\begin{tabular}{lcccccc}\n\\toprule 抽取方案 & 平均技能数/条 & 秩相关 & 前 15 项重合 & 逐条 Jaccard & 岗位类别一致率 & "
          "含 AI 安全的 JD 数 \\\\ \\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}", "pipeline")


def target_role() -> None:
    s = json.loads((ANA / "target_role_summary.json").read_text(encoding="utf-8"))
    core = pd.read_csv(ANA / "target_role_skills.csv")
    core = core[core.share_target >= 0.15].sort_values("share_target", ascending=False)
    rows = [f"{name(r.name)} & {pct(r.share_target, 0)} & {pct(r.share_other_security, 0)} & {r.n_target} \\\\" for r in core.itertuples()]
    write("\\begin{tabular}{lrrr}\n\\toprule 技能 & 目标岗位 & 其他安全岗 & JD 数 \\\\ \\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}", "target_role_skills")
    req = pd.read_csv(ANA / "target_role_requirements.csv")
    dims = {"recruit_type": "招聘类型", "education": "学历要求", "exp_class": "经验要求"}
    lines = []
    for dim, title in dims.items():
        sub = req[req["维度"] == dim]
        lines.append(f"{title} & " + "；".join(f"{r['取值']} {int(r['目标岗位'])}（{pct(r['目标岗位占比'], 0)}）" for _, r in sub.iterrows() if r["目标岗位"] > 0) + " \\\\")
    lines.append(f"城市 & " + "；".join(f"{k} {v}" for k, v in s["city_top"].items()) + " \\\\")
    lines.append(f"社招月薪中位数 & {s['social_salary_median_k']:.1f} 千元（区间中点） \\\\")
    write("\\begin{tabular}{lp{9.5cm}}\n\\toprule 维度 & 分布 \\\\ \\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}", "target_role_requirements")


def run_cost(r: dict) -> float:
    """一次运行的估算费用（元）。接口返回的 completion_tokens 已经包含推理 token，不能再加一次。"""
    pin, pout = PRICE.get(r["model"], (0.0, 0.0))
    return (r["prompt_tokens_total"] * pin + r["completion_tokens_total"] * pout) / 1e6


def cost() -> None:
    rows = []
    for path in sorted(OUT.glob("llm_run_*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["run_tag"] not in LABEL:
            continue
        reasoning = f"（含推理 {r['reasoning_tokens_total']:,}）" if r.get("reasoning_tokens_total") else ""
        rows.append(f"{LABEL[r['run_tag']]} & {r['jds']} & {r['prompt_tokens_total']:,} & {r['completion_tokens_total']:,}{reasoning} & "
                    f"{r['latency_s_mean']:.1f} & {run_cost(r):.2f} \\\\")
    write("\\begin{tabular}{lrrrrr}\n\\toprule 运行 & JD 数 & 输入 token & 输出 token & 平均时延/s & 估算费用/元 \\\\ \\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", "cost")


def tests() -> None:
    t = pd.read_csv(OUT / "paired_tests.csv")
    rows = []
    for r in t.itertuples():
        subset = f"（子集 {int(r.subset_n)} 条）" if "subset_n" in t.columns and pd.notna(getattr(r, "subset_n", float("nan"))) else ""
        rows.append(f"{LABEL.get(r.system_a, r.system_a)} 对 {LABEL.get(r.system_b, r.system_b)}{subset} & {int(r.a_only_correct)} & {int(r.b_only_correct)} & {r.p_value:.3f}")
    write("\\begin{tabular}{lrrr}\n\\toprule 比较（A 对 B） & 仅 A 对 & 仅 B 对 & $p$ 值 \\\\ \\midrule\n" + "\n".join(f"{x} \\\\" for x in rows) +
          "\n\\bottomrule\n\\end{tabular}", "paired_tests")


def numbers() -> None:
    """把正文里要引用的关键数字写成 LaTeX 宏（report/numbers.tex），正文不手抄数字。"""
    s = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    ci = pd.read_csv(OUT / "metrics_bootstrap_ci.csv").set_index("system")
    clean = json.loads((ROOT / "data" / "processed" / "cleaning_report.json").read_text(encoding="utf-8"))
    summary = json.loads((ANA / "analysis_summary.json").read_text(encoding="utf-8"))
    target = json.loads((ANA / "target_role_summary.json").read_text(encoding="utf-8"))
    adjudication = json.loads((ROOT / "data" / "annotations" / "adjudication_log.json").read_text(encoding="utf-8"))
    t = load_taxonomy()
    n = {"CorpusN": clean["corpus"], "NowcoderN": clean["by_source"]["nowcoder"], "TencentN": clean["by_source"]["tencent"],
         "RawN": clean["raw_records"], "DedupN": clean["after_exact_dedup"], "NearDupRemoved": clean["near_duplicates_removed"],
         "RelevantN": clean["after_relevance"], "ManualExcluded": clean["manual_excluded"], "PiiHits": clean["jd_with_pii"],
         "TaxSkills": len(t.skills), "TaxAliases": sum(len(s.aliases) for s in t.skills),
         "GoldJDs": int(s.loc["regex", "n_jds"]), "GoldPairs": int(s.loc["regex", "skill_pairs_gold"]),
         "Borderline": int(sum(len(v) for v in [adjudication["borderline"]])),
         "AdjAdded": len(adjudication["added"]), "AdjRemoved": len(adjudication["removed"]),
         "Communities": summary["network"]["communities"], "NetNodes": summary["network"]["nodes"],
         "NetEdges": summary["network"]["edges"], "KmeansK": summary["kmeans"]["k"],
         "AiSentences": summary["n_ai_sentences"], "TargetN": target["n_target"], "TargetOtherN": target["n_other_security"],
         "TargetIntern": target["recruit_type"].get("实习", 0), "TargetCampus": target["recruit_type"].get("校招", 0),
         "TargetSocial": target["recruit_type"].get("社招", 0)}
    for label, key in (("Regex", "regex"), ("Llm", "qwen27b_hints"), ("Union", "hybrid_union"), ("Inter", "hybrid_intersect"),
                       ("NoHints", "qwen27b_nohints"), ("Structured", "qwen27b_structured"), ("Recall", "qwen27b_recall"),
                       ("NineB", "qwen9b_hints"), ("HybNine", "hybrid9b"), ("HybNineKeep", "hybrid9b_keeponly"),
                       ("HybTwentySeven", "hybrid27b"), ("HybTwentySevenKeep", "hybrid27b_keeponly")):
        if key not in s.index:
            continue
        for metric, short in (("precision", "P"), ("recall", "R"), ("f1", "F"), ("macro_f1", "MacroF"), ("role_acc", "RoleAcc"),
                              ("education_acc", "EduAcc"), ("exp_class_acc", "ExpAcc"), ("role_macro_f1", "RoleMacroF"),
                              ("education_macro_f1", "EduMacroF"), ("exp_class_macro_f1", "ExpMacroF"),
                              ("skills_per_jd_pred", "PerJd")):
            n[f"{label}{short}"] = round(float(s.loc[key, metric]) * (100 if metric != "skills_per_jd_pred" else 1), 1)
        for metric in ("f1", "precision", "recall"):
            n[f"{label}{metric[0].upper()}Lo"] = round(float(ci.loc[key, f"{metric}_lo"]) * 100, 1)
            n[f"{label}{metric[0].upper()}Hi"] = round(float(ci.loc[key, f"{metric}_hi"]) * 100, 1)
    for label, key in (("HybNine", "hybrid9b"), ("HybNineKeep", "hybrid9b_keeponly"), ("HybTwentySeven", "hybrid27b"),
                       ("HybTwentySevenKeep", "hybrid27b_keeponly")):
        if key not in ci.index:
            continue
        n[f"{label}Diff"] = f"{float(ci.loc[key, 'f1_diff_mean']) * 100:+.1f}"
        n[f"{label}DiffLo"] = f"{float(ci.loc[key, 'f1_diff_lo']) * 100:.1f}"
        n[f"{label}DiffHi"] = f"{float(ci.loc[key, 'f1_diff_hi']) * 100:.1f}"
        n[f"{label}Tokens"] = f"{s.loc[key, 'prompt_tokens_total'] / s.loc[key, 'n_jds']:,.0f}"
        n[f"{label}Latency"] = f"{float(s.loc[key, 'latency_s_mean']):.1f}"
    flow_path = OUT / "decision_flow.csv"
    if flow_path.exists():                   # 各系统相对正则基线保留 / 剔除 / 新增的技能对
        flow = pd.read_csv(flow_path).set_index("system")
        for label, key in (("HybNine", "hybrid9b"), ("HybTwentySeven", "hybrid27b"), ("Llm", "qwen27b_hints"), ("NineB", "qwen9b_hints")):
            if key in flow.index:
                for column, short in (("regex_tp_kept", "TpKept"), ("regex_tp_dropped", "TpDropped"), ("regex_fp_kept", "FpKept"),
                                      ("regex_fp_removed", "FpRemoved"), ("extra_tp", "ExtraTp"), ("extra_fp", "ExtraFp")):
                    n[f"{label}{short}"] = int(flow.loc[key, column])
    per = pd.read_csv(OUT / "per_skill_metrics.csv")
    main_per = per[per.system == "qwen27b_hints"]
    by_category = main_per.groupby("category")[["tp", "gold_n"]].sum()
    for category, short in (("ai", "Ai"), ("cert", "Cert"), ("dev", "Dev"), ("net", "Net"), ("sec", "Sec"), ("soft", "Soft"), ("sys", "Sys")):
        if category in by_category.index:
            n[f"LlmRecall{short}"] = f"{float(by_category.loc[category, 'tp'] / by_category.loc[category, 'gold_n']) * 100:.0f}"
    for key, label in (("hybrid9b_keeponly", "PipeNine"), ("hybrid27b_keeponly", "PipeTwentySevenKeep"), ("regex", "PipeRegex")):   # 全量语料上各方案与主实验的一致性
        row = summary.get("pipeline_agreement", {}).get(key) or {}
        for source, short, digits in (("spearman_vs_main", "Spearman", 3), ("top15_overlap_vs_main", "Top", 0),
                                      ("mean_jaccard_vs_main", "Jaccard", 3), ("role_agreement_vs_main", "RoleAgree", 3),
                                      ("ai_security_jds", "AiSecN", 0)):
            value = row.get(source)
            if value is not None and pd.notna(value):
                n[f"{label}{short}"] = int(value) if digits == 0 else round(float(value), digits)
    n["RegexPerJd"] = round(float(s.loc["regex", "skills_per_jd_pred"]), 1)
    n["GoldPerJd"] = round(float(s.loc["regex", "skills_per_jd_gold"]), 1)
    n["SkillsPerJdGold"] = n["GoldPerJd"]
    for pattern, key in (("任意 AI 相关表述（以上任一）", "AiAny"), ("大模型 / LLM", "AiLlm"), ("提示工程 / Agent / RAG", "AiAgent"),
                         ("AI 安全 / 治理", "AiSec"), ("机器学习 / 深度学习", "AiMl"), ("数据 / 算力 / MLOps", "AiOps")):
        n[key] = round(float(summary["ai_patterns"][pattern]) * 100, 1)
    n["Modularity"] = summary["network"]["modularity"]
    n["ARI"] = summary["kmeans"]["ari_vs_role"]
    edu = pd.read_csv(ANA / "education_by_role.csv").drop(columns="role").sum()
    exp = pd.read_csv(ANA / "experience_by_role.csv").drop(columns="role").sum()
    for col, key in (("本科", "EduBachelor"), ("硕士", "EduMaster"), ("未提及", "EduNA"), ("大专", "EduJunior"), ("不限", "EduAny")):
        n[key] = int(edu.get(col, 0))
    for col, key in (("应届/在校", "ExpFresh"), ("3-5年", "ExpMid"), ("5年以上", "ExpSenior"), ("未提及", "ExpNA"), ("1-3年", "ExpJunior")):
        n[key] = int(exp.get(col, 0))
    sal = pd.read_csv(ANA / "salary_by_recruit_type.csv").set_index("recruit_type")
    for col, key in (("实习", "SalaryIntern"), ("校招", "SalaryCampus"), ("社招", "SalarySocial")):
        n[key] = f"{sal.loc[col, 'mid_median']:.1f}"
    n["SalaryWithN"] = int(sal.n_with_salary.sum())
    src = pd.read_csv(ANA / "ai_mentions_by_source.csv").set_index("source")
    for col, key in (("nowcoder", "AiAnyNowcoder"), ("tencent", "AiAnyTencent")):
        n[key] = round(float(src.loc[col, "任意 AI 相关表述（以上任一）"]) * 100, 1)
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("llm_run_*.json")]
    runs = [r for r in runs if r["run_tag"] in LABEL]
    n["TotalCost"] = f"{sum(run_cost(r) for r in runs):.1f}"
    n["PromptTokens"] = f"{sum(r['prompt_tokens_total'] for r in runs):,}"
    n["CompletionTokens"] = f"{sum(r['completion_tokens_total'] for r in runs):,}"
    n["MainLatency"] = json.loads((OUT / "llm_run_qwen27b_hints.json").read_text(encoding="utf-8"))["latency_s_mean"]
    subset_path = OUT / "metrics_subsets.csv"
    for key in ("ThinkP", "ThinkR", "ThinkF", "ThinkBaseP", "ThinkBaseR", "ThinkBaseF"):
        n.setdefault(key, "--")          # 思考模式子集还没跑完时先占位
    n.setdefault("ThinkN", "39")
    if subset_path.exists():
        sub = pd.read_csv(subset_path)
        for run, label, base_label in (("qwen27b_thinking", "Think", "ThinkBase"), ("qwen27b_thinking@parsed", "ThinkParsed", "ThinkParsedBase")):
            for sysname, tag in (("qwen27b_thinking", label), ("qwen27b_hints", base_label)):
                row = sub[(sub.subset_run == run) & (sub.system == sysname)]
                if len(row):
                    row = row.iloc[0]
                    n[f"{tag}N"] = int(row.n_jds)
                    for metric, short in (("precision", "P"), ("recall", "R"), ("f1", "F")):
                        n[f"{tag}{short}"] = round(float(row[metric]) * 100, 1)
    for key in ("ThinkParsedP", "ThinkParsedR", "ThinkParsedF", "ThinkParsedBaseP", "ThinkParsedBaseR", "ThinkParsedBaseF", "ThinkParsedN"):
        n.setdefault(key, "--")
    think_path = OUT / "llm_run_qwen27b_thinking.json"
    if think_path.exists():
        r = json.loads(think_path.read_text(encoding="utf-8"))
        n["ThinkJds"], n["ThinkApiOk"], n["ThinkParseOk"] = int(r["jds"]), int(r["api_ok"]), int(r["parse_ok"])
        n["ThinkLatencyMedianMin"] = f"{pd.read_csv(OUT / 'llm_pred_qwen27b_thinking.csv').latency_s.median() / 60:.1f}"
        pin, pout = PRICE.get(r["model"], (0, 0))
        main_run = json.loads((OUT / "llm_run_qwen27b_hints.json").read_text(encoding="utf-8"))
        per_jd = lambda run: run_cost(run) / run["jds"]
        n["ThinkCostRatio"] = f"{per_jd(r) / per_jd(main_run):.0f}"
    n["RegexTp"] = int(s.loc["regex", "tp"])
    n["RegexFp"] = int(s.loc["regex", "fp"])
    tests = pd.read_csv(OUT / "paired_tests.csv")
    think_test = tests[(tests.system_a == "qwen27b_thinking") & (tests.system_b == "qwen27b_hints")]
    if len(think_test):
        n["ThinkMainPValue"] = fmt_p(think_test.iloc[0].p_value)
    main_test = tests[(tests.system_a == "qwen27b_hints") & (tests.system_b == "regex")]
    if len(main_test):
        n["MainPValue"] = fmt_p(main_test.iloc[0].p_value)
        n["MainOnlyLlm"] = int(main_test.iloc[0].a_only_correct)
        n["MainOnlyRegex"] = int(main_test.iloc[0].b_only_correct)
    for key, label in (("hybrid9b", "HybNine"), ("hybrid9b_keeponly", "HybNineKeep"), ("hybrid27b_keeponly", "HybTwentySevenKeep")):
        row = tests[(tests.system_a == key) & (tests.system_b == "regex")]
        if len(row):
            n[f"{label}PValue"] = fmt_p(row.iloc[0].p_value)
            n[f"{label}OnlyHyb"] = int(row.iloc[0].a_only_correct)
            n[f"{label}OnlyRegex"] = int(row.iloc[0].b_only_correct)
    for key, label in (("hybrid9b_keeponly", "MainVsHybNineKeep"), ("hybrid27b_keeponly", "MainVsHybTwentySevenKeep")):
        row = tests[(tests.system_a == "qwen27b_hints") & (tests.system_b == key)]   # 判定式方案与 27B 单次抽取的配对比较
        if len(row):
            n[f"{label}OnlyMain"] = int(row.iloc[0].a_only_correct)
            n[f"{label}OnlyHyb"] = int(row.iloc[0].b_only_correct)
            n[f"{label}PValue"] = fmt_p(row.iloc[0].p_value)
    audit = pd.read_csv(ROOT / "data" / "annotations" / "adjudication_sheet.csv", dtype=str)
    audit_labels = {}
    for path in sorted((ROOT / "data" / "annotations" / "decisions").glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("#", 1)[0].strip().split(None, 2)
            if parts:
                audit_labels[parts[0]] = parts[1].upper()
    for key, label in (("hybrid9b", "HybNine"), ("hybrid27b", "HybTwentySeven"), ("qwen27b_hints", "Llm"), ("qwen9b_hints", "NineB")):
        path = OUT / f"llm_run_{key}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        n[f"{label}CostFull"] = f"{run_cost(r):.2f}"
        n[f"{label}LatencyFull"] = f"{r['latency_s_mean']:.1f}"
        if "candidates_per_jd_mean" in r:
            n[f"{label}Candidates"] = f"{r['candidates_per_jd_mean']:.1f}"
            n[f"{label}Dropped"] = f"{r['dropped_per_jd_mean']:.2f}"
            n[f"{label}Added"] = f"{r['added_per_jd_mean']:.2f}"
            n[f"{label}ParseOk"] = int(r["parse_ok"])
    audited = audit[audit.kind == "audit"]
    n["AuditN"] = len(audited)
    n["AuditKept"] = sum(audit_labels.get(p) == "Y" for p in audited.pair_id)
    n["AuditBorder"] = sum(audit_labels.get(p) == "B" for p in audited.pair_id)
    n["DevJDs"] = 6
    TAB.mkdir(parents=True, exist_ok=True)
    (ROOT / "report" / "numbers.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in n.items()) + "\n", encoding="utf-8")


def round1() -> None:
    """标注复核前（gold_round1.jsonl，不排除边界）与复核后的指标对比。"""
    from src.evaluate import _prf, classification_metrics, load_systems, skill_counts, to_sets
    first = {json.loads(l)["jd_id"]: {**json.loads(l), "skills": set(json.loads(l)["skills"])}
             for l in (ROOT / "data" / "annotations" / "gold_round1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    ids = sorted(first)
    preds = {n: to_sets(df) for n, df in load_systems().items()}
    now = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    rows = []
    for label, gold_n in (("第一轮标注", sum(len(first[j]["skills"]) for j in ids)),):
        for sysname in ("regex", "qwen27b_hints"):
            m = _prf(*skill_counts(first, preds[sysname], ids))
            rows.append(f"{label} & {gold_n} & {LABEL[sysname]} & {pct(m['precision'])} & {pct(m['recall'])} & {pct(m['f1'])} \\\\")
    for sysname in ("regex", "qwen27b_hints"):
        r = now.loc[sysname]
        rows.append(f"盲审复核后 & {int(r.skill_pairs_gold)} & {LABEL[sysname]} & {pct(r.precision)} & {pct(r.recall)} & {pct(r.f1)} \\\\")
    write("\\begin{tabular}{lllrrr}\n\\toprule 标注版本 & 金标准技能对 & 系统 & 精确率 & 召回率 & F1 \\\\ \\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}", "round1")


def main() -> None:
    numbers(); round1(); funnel(); corpus(); taxonomy(); summary_table(["regex", "qwen27b_hints", "hybrid_union", "hybrid_intersect"], "main_results")
    summary_table(["regex", "qwen27b_hints", "hybrid_union", "hybrid_intersect", "qwen27b_nohints", "qwen27b_structured",
                   "qwen27b_recall", "qwen9b_hints"] + HYBRID_ORDER[2:], "all_systems")
    field_table(["regex", "qwen27b_hints", "hybrid_union"]); variants(); strata(); hybrid_table("hybrid")
    top_skills(); role_skills(); communities()
    kmeans(); ai_mentions(); errors(); target_role(); pipeline_table(); cost(); tests()
    print("tables:", len(list(TAB.glob("*.tex"))))


if __name__ == "__main__":
    main()
