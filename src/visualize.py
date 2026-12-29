"""绘制报告用图：读取 data/outputs/ 下的统计结果，输出到 figures/（PDF + PNG）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch

from src.analyze import load_main
from src.extract_llm import ROLES
from src.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
ANA = OUT / "analysis"
FIG = ROOT / "figures"
ROLE_SHORT = {"安全攻防研究": "攻防研究", "安全研发": "安全研发", "安全运营服务": "安全运营", "安全管理合规": "管理合规",
              "网络工程": "网络工程", "运维/技术支持": "运维/支持", "其他": "其他"}
CAT_COLOR = {"net": "#4C78A8", "sec": "#E45756", "sys": "#54A24B", "dev": "#F58518", "ai": "#B279A2",
             "cert": "#72B7B2", "soft": "#9D755D"}
TYPE_COLOR = {"校招": "#4C78A8", "实习": "#F58518", "社招": "#54A24B"}
COMMUNITY_COLOR = ["#4C78A8", "#E45756", "#54A24B", "#B279A2", "#F58518", "#72B7B2", "#9D755D"]
SHORT_NAME = {"大模型应用开发（RAG/Agent/提示工程/AI 工具）": "大模型应用开发", "自动化运维、CI/CD 与 IaC": "自动化运维/CI/CD",
              "高可用、容灾与性能优化": "高可用/性能优化", "DNS/DHCP/VPN/负载均衡等网络服务": "DNS/VPN/负载均衡",
              "网络安全等级保护（等保）": "等保", "终端/主机安全（EDR 等）": "终端/主机安全", "代码审计与软件成分分析": "代码审计/SCA",
              "工控/物联网/车联网/移动端安全": "工控/移动端安全", "网络规划设计、组网与实施": "网络规划与实施",
              "漏洞扫描、验证与安全加固": "漏洞扫描与加固", "安全开发与安全架构（SDL/DevSecOps）": "安全开发/DevSecOps",
              "安全运营与安全监控": "安全运营与监控", "身份认证、权限管理与零信任": "身份认证/零信任",
              "办公软件（Office 等）": "办公软件", "学习能力、责任心与抗压": "学习/责任心/抗压"}
SHORT = {"大模型 / LLM": "大模型/LLM", "生成式 AI / AIGC": "生成式AI/AIGC", "提示工程 / Agent / RAG": "提示工程/Agent/RAG",
         "机器学习 / 深度学习": "机器学习/深度学习", "数据 / 算力 / MLOps": "数据/算力/MLOps",
         "AI 安全 / 治理": "AI安全/治理", "泛 AI（人工智能 / AIOps）": "泛AI/AIOps"}


def setup() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if n in available] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
    plt.rcParams["font.size"] = 10
    FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)


def roles_short(labels) -> list[str]:
    return [ROLE_SHORT.get(l, l) for l in labels]


def fig_corpus(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, (col, title, order) in zip(axes, [
            ("source", "来源", ["nowcoder", "tencent"]), ("recruit_type", "招聘类型", ["校招", "实习", "社招"]),
            ("scope_family", "相关性家族", ["网络安全", "网络工程", "运维/技术支持"]), ("city", "城市（前 10）", None)]):
        counts = df[col].fillna("未标注").value_counts()
        if order:
            counts = counts.reindex(order)
        else:
            counts = counts.head(10)[::-1]
        colors = [TYPE_COLOR.get(i, "#4C78A8") for i in counts.index]
        ax.barh(counts.index.astype(str) if col == "city" else range(len(counts)), counts.values, color=colors)
        if col != "city":
            ax.set_xticks(range(len(counts)), [str(i) for i in counts.index])
        for i, v in enumerate(counts.values):
            ax.text((v if col == "city" else i), (i if col == "city" else v) + 1.2, str(v), ha="left" if col == "city" else "center", va="center", fontsize=9)
        ax.set_title(title)
        ax.set_xlim(0, counts.max() * 1.18 if col == "city" else None)
        if col != "city":
            ax.set_ylim(0, counts.max() * 1.18)
    fig.suptitle(f"语料构成（n={len(df)}）", y=1.04)
    save(fig, "fig_corpus")


def fig_roles() -> None:
    t = pd.read_csv(ANA / "role_by_recruit_type.csv").set_index("role")
    cols = ["校招", "实习", "社招"]
    t = t[cols].loc[[r for r in ROLES if r in t.index]][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    left = np.zeros(len(t))
    for c in cols:
        ax.barh(roles_short(t.index), t[c], left=left, color=TYPE_COLOR[c], label=c)
        left += t[c].values
    for i, total in enumerate(t.sum(axis=1)):
        ax.text(total + 1, i, str(int(total)), va="center", fontsize=9)
    ax.set_xlabel("JD 数")
    ax.set_title("岗位类别（模型抽取）与招聘类型")
    ax.legend(ncol=3, frameon=False, loc="lower right")
    save(fig, "fig_roles")


def fig_top_skills() -> None:
    freq = pd.read_csv(ANA / "skill_frequency.csv")
    tech = freq[~freq.category.isin(["cert", "soft"])].head(24).iloc[::-1]
    tech = tech.assign(name=tech.name.map(lambda n: SHORT_NAME.get(n, n)))
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.barh(tech.name, tech.n_jds, color=[CAT_COLOR[c] for c in tech.category])
    for i, (n, sh) in enumerate(zip(tech.n_jds, tech.share)):
        ax.text(n + 1, i, f"{n}（{sh:.0%}）", va="center", fontsize=8.5)
    ax.set_xlim(0, tech.n_jds.max() * 1.2)
    ax.set_xlabel("提到该技能的 JD 数")
    ax.set_title("出现频率最高的 24 项技术技能")
    ax.legend(handles=[Patch(color=v, label=k) for k, v in CAT_COLOR.items() if k in set(tech.category)],
              ncol=6, frameon=False, loc="lower right", fontsize=8.5)
    save(fig, "fig_top_skills")


def fig_skill_role_heatmap() -> None:
    freq = pd.read_csv(ANA / "skill_frequency.csv")
    roles = [r for r in ROLES if r != "其他"]
    tech = freq[~freq.category.isin(["cert", "soft"])].head(24)
    tech = tech.assign(name=tech.name.map(lambda n: SHORT_NAME.get(n, n)))
    size = pd.read_csv(ANA / "role_by_recruit_type.csv").set_index("role")["total"]
    mat = np.array([[row[f"n_{r}"] / size[r] for r in roles] for row in tech.to_dict("records")]) * 100
    fig, ax = plt.subplots(figsize=(8, 7.2))
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(len(roles)), roles_short(roles), rotation=20)
    ax.set_yticks(range(len(tech)), tech.name)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}" if mat[i, j] >= 0.5 else "", ha="center", va="center", fontsize=7.5,
                    color="white" if mat[i, j] > mat.max() * 0.6 else "#333")
    ax.spines[:].set_visible(False)
    ax.set_title("各岗位类别中提到该技能的 JD 占比（%）")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    save(fig, "fig_skill_role_heatmap")


def fig_network() -> None:
    taxonomy = load_taxonomy()
    nodes = pd.read_csv(ANA / "cooccurrence_nodes.csv").set_index("skill")
    edges = pd.read_csv(ANA / "cooccurrence_edges.csv")
    comms = pd.read_csv(ANA / "communities.csv")
    membership = {sid: i for i, ids in enumerate(comms.member_ids) for sid in ids.split(",")}
    graph = nx.Graph()
    for s in nodes.index:
        graph.add_node(s)
    for e in edges.itertuples():
        graph.add_edge(e.a, e.b, weight=e.count)
    pos = nx.spring_layout(graph, seed=3, k=1.6, weight=None, iterations=500)
    # 用力学布局把每个节点再推开一些，减少标签重叠
    for _ in range(400):
        moved = {n: np.zeros(2) for n in graph}
        items = list(graph.nodes)
        for i, u in enumerate(items):
            for v in items[i + 1:]:
                d = pos[u] - pos[v]
                dist = np.linalg.norm(d) or 1e-6
                push = (0.22 / dist ** 2) * d / dist
                moved[u] += push
                moved[v] -= push
        for n in graph:
            pos[n] = pos[n] + moved[n]
    colors = [COMMUNITY_COLOR[membership.get(s, 0) % len(COMMUNITY_COLOR)] for s in graph.nodes]
    sizes = [120 + 24 * nodes.loc[s, "n_jds"] for s in graph.nodes]
    fig, ax = plt.subplots(figsize=(11, 9))
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.2, width=[0.3 + graph[u][v]["weight"] / 10 for u, v in graph.edges], edge_color="#555")
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=colors, node_size=sizes, alpha=0.9, linewidths=0)
    labels = {s: SHORT_NAME.get(taxonomy.by_id[s].name, taxonomy.by_id[s].name) for s in graph.nodes}
    text = nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=8.5)
    for t in text.values():
        t.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
    ax.margins(0.08)
    ax.axis("off")
    legend = [Patch(color=COMMUNITY_COLOR[i], label=f"社区 {i + 1}（{int(row['size'])} 项）") for i, row in comms.iterrows()]
    ax.legend(handles=legend, loc="lower left", frameon=False, title="Louvain 社区")
    ax.set_title("技能共现网络（节点大小 = 出现次数，边宽 = 共现次数）")
    save(fig, "fig_network")


def fig_kmeans() -> None:
    emb = pd.read_csv(ANA / "kmeans_embedding.csv")
    prof = pd.read_csv(ANA / "kmeans_profile.csv").sort_values("cluster")
    cont = pd.read_csv(ANA / "kmeans_vs_role.csv").set_index("cluster")
    roles = list(cont.columns)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for c in sorted(emb.cluster.unique()):
        sub = emb[emb.cluster == c]
        ax.scatter(sub.x, sub.y, s=26, alpha=0.75, color=COMMUNITY_COLOR[c], label=f"簇 {c}（n={len(sub)}）")
    ax.set_xlabel("主成分 1"); ax.set_ylabel("主成分 2")
    ax.set_title("JD × 技能矩阵的 K-Means 聚类（PCA 投影）")
    ax.legend(frameon=False)
    ax = axes[1]
    share = cont.div(cont.sum(axis=1), axis=0).loc[sorted(cont.index)] * 100
    im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(roles)), roles_short(roles), rotation=25)
    ax.set_yticks(range(len(share)), [f"簇 {c}" for c in share.index])
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            if share.values[i, j] >= 0.5:
                ax.text(j, i, f"{share.values[i, j]:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if share.values[i, j] > 60 else "#333")
    ax.spines[:].set_visible(False)
    ax.set_title("各簇内岗位类别构成")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    save(fig, "fig_kmeans")


def fig_ai() -> None:
    overall = pd.read_csv(ANA / "ai_mentions.csv").set_index("pattern")
    roles = pd.read_csv(ANA / "ai_mentions_by_role.csv").set_index("role")
    patterns = [p for p in roles.columns if p != "n_jds"]
    order = [p for p in patterns if p != "任意 AI 相关表述（以上任一）"] + ["任意 AI 相关表述（以上任一）"]
    order = order[::-1]
    role_order = [r for r in ROLES if r in roles.index]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    vals = [overall.loc[p, "share"] * 100 for p in order]
    ax.barh([SHORT.get(p, p) for p in order], vals, color="#B279A2")
    for i, v in enumerate(vals):
        ax.text(v + 0.6, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_title("全语料中提到该类表述的 JD 占比")
    ax = axes[1]
    short = [SHORT.get(p, p) for p in order]
    width = 0.8 / len(role_order)
    for k, r in enumerate(role_order):
        ax.barh(np.arange(len(order)) + k * width - 0.4 + width / 2, [roles.loc[r, p] * 100 for p in order],
                height=width, color=COMMUNITY_COLOR[k], label=ROLE_SHORT[r])
    ax.set_yticks(range(len(order)), short)
    ax.set_xlabel("占该类岗位 JD 的比例（%）")
    ax.set_title("按岗位类别")
    ax.legend(ncol=3, frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("JD 中 AI / 大模型相关表述的出现频率", y=1.02)
    save(fig, "fig_ai")


EDU_COLOR = {"不限": "#F0F0F0", "大专": "#C6DBEF", "本科": "#6BAED6", "硕士": "#2171B5", "博士": "#08306B", "未提及": "#BBBBBB"}
EXP_COLOR = {"不限": "#F0F0F0", "应届/在校": "#FDD0A2", "1-3年": "#FDAE6B", "3-5年": "#F16913", "5年以上": "#A63603", "未提及": "#BBBBBB"}


def fig_edu_exp() -> None:
    edu = pd.read_csv(ANA / "education_by_role.csv").set_index("role")
    exp = pd.read_csv(ANA / "experience_by_role.csv").set_index("role")
    roles = [r for r in ROLES if r in edu.index]
    edu_order = [c for c in EDU_COLOR if c in edu.columns]
    exp_order = [c for c in EXP_COLOR if c in exp.columns]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, table, order, colors, title in [(axes[0], edu, edu_order, EDU_COLOR, "学历要求"),
                                            (axes[1], exp, exp_order, EXP_COLOR, "经验要求")]:
        share = table.loc[roles, order].div(table.loc[roles].sum(axis=1), axis=0) * 100
        left = np.zeros(len(roles))
        for c in order:
            ax.barh(roles_short(roles), share[c], left=left, color=colors[c], label=c, edgecolor="white")
            left += share[c].values
        ax.set_title(title + "（按岗位类别，%）")
        ax.set_xlim(0, 100)
        ax.legend(ncol=len(order), frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "fig_edu_exp")


def fig_regex_vs_llm() -> None:
    freq = pd.read_csv(ANA / "regex_vs_llm_frequency.csv")
    summary = pd.read_csv(OUT / "metrics_summary.csv").set_index("system")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    tech = freq[freq.category.isin(["net", "sec", "sys", "dev", "ai"])]
    ax.scatter(tech.n_regex, tech.n_llm, s=30, color="#4C78A8", alpha=0.8, label="技术技能")
    soft = freq[freq.category.isin(["cert", "soft"])]
    ax.scatter(soft.n_regex, soft.n_llm, s=30, color="#F58518", alpha=0.8, label="证书/素养")
    lim = max(freq.n_regex.max(), freq.n_llm.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#999", lw=1, ls="--")
    for row in freq.head(9).itertuples():
        ax.annotate(row.name, (row.n_regex, row.n_llm), fontsize=8.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("正则基线抽到的 JD 数"); ax.set_ylabel("大模型抽到的 JD 数")
    ax.set_title("各技能在全语料上的抽取频次")
    ax.legend(frameon=False)
    ax = axes[1]
    systems = [("regex", "正则基线"), ("qwen27b_hints", "Qwen3.5-27B")]
    metrics = [("precision", "精确率"), ("recall", "召回率"), ("f1", "F1")]
    width = 0.36
    for k, (key, label) in enumerate(systems):
        vals = [summary.loc[key, m] for m, _ in metrics]
        ax.bar(np.arange(len(metrics)) + (k - 0.5) * width, vals, width, label=label, color=["#4C78A8", "#E45756"][k])
        for i, v in enumerate(vals):
            ax.text(i + (k - 0.5) * width, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_title("测试集上的技能抽取指标（117 条）")
    ax.legend(frameon=False)
    save(fig, "fig_regex_vs_llm")


def fig_errors() -> None:
    es = pd.read_csv(OUT / "error_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, system, title in [(axes[0], "regex", "正则基线"), (axes[1], "qwen27b_hints", "Qwen3.5-27B")]:
        sub = es[es.system == system]
        fn = sub[sub.error_type == "FN"].sort_values("n")
        fp = sub[sub.error_type == "FP"].sort_values("n")
        cats = list(fn.category) + list(fp.category)
        vals = list(fn.n) + list(fp.n)
        colors = ["#E45756"] * len(fn) + ["#4C78A8"] * len(fp)
        ax.barh(range(len(cats)), vals, color=colors)
        ax.set_yticks(range(len(cats)), cats, fontsize=8.5)
        for i, (v, s) in enumerate(zip(vals, list(fn.share) + list(fp.share))):
            ax.text(v + 0.6, i, f"{v}（{s:.0%}）", va="center", fontsize=8)
        ax.set_xlim(0, max(vals) * 1.3)
        ax.set_title(f"{title}：漏抽 {int(fn.n.sum())} 条，误抽 {int(fp.n.sum())} 条")
        ax.legend(handles=[Patch(color="#E45756", label="漏抽（FN）"), Patch(color="#4C78A8", label="误抽（FP）")], frameon=False, loc="lower right")
    save(fig, "fig_errors")


def fig_target_role() -> None:
    prof = pd.read_csv(ANA / "target_role_skills.csv").head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(prof.name, prof.share_target * 100, color="#B279A2", label="AI/大模型安全相关 JD")
    ax.barh(prof.name, -prof.share_other_security * 100, color="#9ECAE1", label="其他安全类 JD")
    ax.set_yticks(range(len(prof)), prof.name)
    for i, (a, b) in enumerate(zip(prof.share_target * 100, prof.share_other_security * 100)):
        ax.text(a + 0.8, i, f"{a:.0f}%", va="center", fontsize=8.5)
        ax.text(-b - 0.8, i, f"{b:.0f}%", va="center", ha="right", fontsize=8.5)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xticks([-60, -40, -20, 0, 20, 40, 60, 80], ["60", "40", "20", "0", "20", "40", "60", "80"])
    ax.set_xlim(-70, 95)
    ax.set_xlabel("提到该技能的 JD 占比（%）")
    ax.set_title("目标岗位的技能画像：与其他安全类岗位对比")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_target_role")


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制图表")
    parser.add_argument("--main", default="qwen27b_hints")
    args = parser.parse_args()
    setup()
    df = load_main(args.main)
    fig_corpus(df); fig_roles(); fig_top_skills(); fig_skill_role_heatmap(); fig_network(); fig_kmeans()
    fig_ai(); fig_edu_exp(); fig_regex_vs_llm(); fig_errors()
    if (ANA / "target_role_skills.csv").exists():
        fig_target_role()
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
