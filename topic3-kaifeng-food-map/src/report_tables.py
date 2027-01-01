"""报告用图与表：从 data/outputs 的结果生成 figures/fig_*.png 与 report/tables/*.tex、report/macros.tex。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

OUT = config.OUTPUTS
TAB = config.REPORT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
FIG = config.FIGURES
MACROS: dict[str, str] = {}

METHOD_KEY = {"rule": "Rule", "embed": "Embed", "embed_rerank": "EmbedRerank", "llm": "Llm", "fusion": "Fusion", "fusion_anti": "FusionAnti"}
METHOD_ZH = {"rule": "规则匹配", "embed": "bge-m3 向量", "embed_rerank": "向量 + 重排", "llm": "GLM-Z1 直接打分", "fusion": "融合", "fusion_anti": "融合 + 反网红化"}
PERSONA_KEY = {f"P{i:02d}": f"P{i:02d}" for i in range(1, 11)}


def macro(name: str, value) -> None:
    MACROS[name] = str(value)


def tex(s: str) -> str:
    return str(s).replace("\\", "\\textbackslash ").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def write_tex(name: str, body: str) -> None:
    (TAB / name).write_text(body, encoding="utf-8")


# ------------------------------------------------------------------ 数据表
def tables_data(data: dict) -> None:
    st = data["stats"]
    stores, dishes = data["stores"], data["dishes"]
    macro("NStores", st["n_stores"]); macro("NDishes", st["n_dishes"]); macro("NWithPrice", st["with_price"]); macro("NWithRating", st["with_rating"])
    macro("NCtrip", st["ctrip"]); macro("NCtripCoord", st["with_ctrip_coord"]); macro("NWiki", st["wiki_found"])
    macro("NA ", len([s for s in stores if s["addr_grade"] == "A"])); macro("NAGrdA", st["addr_grade"].get("A", 0)); macro("NAGrdB", st["addr_grade"].get("B", 0)); macro("NAGrdC", st["addr_grade"].get("C", 0))
    macro("NPGrdA", st["price_grade"].get("A", 0)); macro("NPGrdB", st["price_grade"].get("B", 0)); macro("NPGrdC", st["price_grade"].get("C", 0))
    rows = [
        ("门店总数", str(st["n_stores"]), "携程平台结构化 %d 家；仅见于探店文章 %d 家" % (st["ctrip"], st["n_stores"] - st["ctrip"])),
        ("有人均价格", str(st["with_price"]), "其中平台人均 %d 家；文章“人均”表述 %d 家" % (sum(1 for s in stores if s["data_source"].startswith("携程") and s["price"]), sum(1 for s in stores if not s["price_grade"] == "C" and not s["data_source"].startswith("携程") and s["price"]))),
        ("有评分 / 评价数", str(st["with_rating"]), "均为携程平台评分与点评数"),
        ("有门店级坐标", str(st["with_ctrip_coord"]), "携程单店页 WGS-84 坐标；其余为街道级或片区级"),
        ("地址核验 A / B / C", "%d / %d / %d" % (st["addr_grade"].get("A", 0), st["addr_grade"].get("B", 0), st["addr_grade"].get("C", 0)), "A 多源互证；B 单一来源；C 仅片区"),
        ("价格核验 A / B / C", "%d / %d / %d" % (st["price_grade"].get("A", 0), st["price_grade"].get("B", 0), st["price_grade"].get("C", 0)), "C 为没有来源价格（须标注为估计）"),
        ("菜品 / 特产条目", str(st["n_dishes"]), "有维基百科条目并经匹配校验 %d 条；附 CC 许可图片 %d 张" % (st["wiki_found"], len(list((config.DATA / "images").glob("*.jpg"))))),
        ("片区", str(len(st["area"])), "、".join(f"{k} {v}" for k, v in sorted(st["area"].items(), key=lambda x: -x[1]))),
    ]
    body = "\\begin{tabular}{@{}lrl@{}}\n\\toprule 项目 & 数量 & 说明 \\\\\n\\midrule\n" + "\n".join(f"{tex(a)} & {tex(b)} & {tex(c)} \\\\" for a, b, c in rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write_tex("data.tex", body)


# ------------------------------------------------------------------ 推荐结果
def tables_rec(data: dict) -> None:
    df = pd.read_csv(OUT / "rec_eval.csv")
    agg = df.groupby("method")[["ndcg10", "gt_mean10", "rel10", "budget_viol", "avoid_viol", "auth10", "areas10", "pop_share10"]].mean()
    order = ["rule", "embed", "embed_rerank", "llm", "fusion", "fusion_anti"]
    lines = []
    for m in order:
        r = agg.loc[m]
        macro(f"Ndcg{METHOD_KEY[m]}", f"{r.ndcg10:.3f}")
        macro(f"Gt{METHOD_KEY[m]}", f"{r.gt_mean10:.3f}")
        macro(f"Rel{METHOD_KEY[m]}", f"{r.rel10:.1f}")
        macro(f"Budv{METHOD_KEY[m]}", f"{r.budget_viol:.1f}")
        macro(f"Avdv{METHOD_KEY[m]}", f"{r.avoid_viol:.1f}")
        macro(f"Auth{METHOD_KEY[m]}", f"{r.auth10:.2f}")
        macro(f"Areas{METHOD_KEY[m]}", f"{r.areas10:.1f}")
        macro(f"Pop{METHOD_KEY[m]}", f"{r.pop_share10:.2f}")
        lines.append(f"{METHOD_ZH[m]} & {r.ndcg10:.3f} & {r.gt_mean10:.3f} & {r.rel10:.1f} & {r.budget_viol:.1f} & {r.avoid_viol:.1f} & {r.auth10:.2f} & {r.areas10:.1f} & {r.pop_share10:.2f} \\\\")
    body = ("\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule 方法 & nDCG@10 & 真值均值@10 & 相关店数@10 & 预算违反 & 忌口违反 & 真实感 & 片 区数 & 热门集中 \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write_tex("rec_eval.tex", body)
    # 画像 × 方法 nDCG
    piv = df.pivot(index="persona", columns="method", values="ndcg10").loc[[f"P{i:02d}" for i in range(1, 11)], order]
    head = " & ".join(METHOD_ZH[m] for m in order)
    lines = [f"{p} & " + " & ".join(f"{piv.loc[p, m]:.2f}" for m in order) + " \\\\" for p in piv.index]
    body = f"\\begin{{tabular}}{{@{{}}l{'c' * len(order)}@{{}}}}\n\\toprule 画像 & {head} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write_tex("rec_rank.tex", body)
    # 统计检验：fusion_anti vs 其他（配对 Wilcoxon）
    from scipy.stats import wilcoxon
    ok = True
    for m in ["rule", "embed", "embed_rerank", "llm", "fusion"]:
        d = piv["fusion_anti"] - piv[m]
        try:
            p = wilcoxon(d).pvalue
            macro(f"Pwil{METHOD_KEY[m]}", f"{p:.4f}" if p >= 0.0001 else "$<$0.0001")
        except ValueError:
            pass
    # P03 / P09 top10
    top = json.loads((OUT / "rec_top10.json").read_text(encoding="utf-8"))["top10"]
    by_id = {s["id"]: s for s in data["stores"]}
    for pid, name in (("P03", "pzero3"), ("P09", "pzero9")):
        if pid not in top:
            continue
        rows = []
        for i, x in enumerate(top[pid], 1):
            s = by_id[x["id"]]
            reason = (x.get("reason") or "").replace("\n", " ")[:44]
            rows.append(f"{i} & {tex(s['name'])} & {tex(s['area'])} & {('%.0f' % s['price']) if s.get('price') else '—'} & {x.get('gt', 0):.2f} & {tex(reason)} \\\\")
        body = "\\begin{tabular}{@{}clccccp{7.4cm}@{}}\n\\toprule 序 & 门店 & 片区 & 人均 & 真值 & 推荐理由（LLM，依据门店资料） \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
        write_tex(f"{name}_top10.tex", body)


def figures_rec() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    if not (OUT / "rec_eval.csv").exists():
        return
    df = pd.read_csv(OUT / "rec_eval.csv")
    order = ["rule", "embed", "embed_rerank", "llm", "fusion", "fusion_anti"]
    agg = df.groupby("method").mean(numeric_only=True).loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    labels = [METHOD_ZH[m] for m in order]
    axes[0].bar(labels, agg["ndcg10"], color=["#95a5a6", "#5dade2", "#2e86c1", "#f5b041", "#e67e22", "#c0392b"])
    axes[0].set_title("nDCG@10（10 个画像平均）", fontsize=11)
    for i, v in enumerate(agg["ndcg10"]):
        axes[0].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5)
    axes[0].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[1].bar(labels, agg["budget_viol"], color="#c0392b", label="预算违反")
    axes[1].bar(labels, agg["avoid_viol"], bottom=agg["budget_viol"], color="#8e44ad", label="忌口违反")
    axes[1].set_title("Top10 中的硬约束违反数", fontsize=11)
    axes[1].legend(fontsize=8)
    axes[1].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[2].bar(labels, agg["pop_share10"], color="#34495e", label="热门店占比")
    axes[2].plot(labels, agg["areas10"] / 10, "o-", color="#27ae60", label="片区数/10")
    axes[2].set_title("热门集中度与片区覆盖", fontsize=11)
    axes[2].legend(fontsize=8)
    axes[2].tick_params(axis="x", rotation=20, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rec_eval.png", dpi=170)
    plt.close(fig)
    piv = df.pivot(index="persona", columns="method", values="ndcg10").loc[[f"P{i:02d}" for i in range(1, 11)], order]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    im = ax.imshow(piv.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(order)), [METHOD_ZH[m] for m in order], rotation=18, fontsize=8.5)
    ax.set_yticks(range(len(piv)), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black" if piv.values[i, j] < 0.6 else "white")
    ax.set_title("各画像下各方法的 nDCG@10", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rec_persona.png", dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 路线
def tables_route() -> None:
    p = OUT / "route.json"
    if not p.exists():
        return
    route = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for i, c in enumerate(route["stops"], 1):
        leg = f"{c['leg_from_prev_m'] / 1000:.1f} km" if c.get("leg_from_prev_m") is not None else "—"
        rows.append(f"{i} & {tex(c['slot'])} & {tex(c['name'])} & {tex(c['area'])} & {('%.0f' % c['price']) if c.get('price') else '—'} & {leg} \\\\")
    body = "\\begin{tabular}{@{}clllcc@{}}\n\\toprule 站 & 时段 & 门店 & 片区 & 人均（元） & 自上一站路程（OSRM） \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write_tex("route.tex", body)
    r = route.get("route", {})
    macro("RouteKm", f"{r.get('distance_m', 0) / 1000:.1f}")
    macro("RouteMin", f"{r.get('duration_s', 0) / 60:.0f}")
    macro("RouteStops", len(route["stops"]))


# ------------------------------------------------------------------ 幻觉
def tables_halluc() -> None:
    p = OUT / "halluc_results.json"
    if not p.exists():
        return
    h = json.loads(p.read_text(encoding="utf-8"))
    df = pd.read_csv(OUT / "halluc_eval.csv")

    def rate(phase, field, label):
        s = df[df.phase == phase][field]
        return 100.0 * (s == label).mean()

    lines = []
    for label, name in (("E1盲测", "E1 盲测（只给店名）"), ("E2有依据", "E2 有依据（给资料卡）")):
        lines.append(f"{name} & {rate(label, 'addr', '对'):.0f} & {rate(label, 'addr', '错(串街)'):.0f} & {rate(label, 'addr', '编造'):.0f} & {rate(label, 'addr', '空'):.0f} & {rate(label, 'price', '对'):.0f} & {rate(label, 'price', '错'):.0f} & {rate(label, 'price', '空'):.0f} & {rate(label, 'dishes', '对'):.0f} \\\\")
    body = ("\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule 设置 & 地址对 & 地址串街 & 地址编造 & 地址空 & 价格对 & 价格错 & 价格空 & 招牌对 \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write_tex("halluc.tex", body)
    for ph, key in (("E1盲测", "EOne"), ("E2有依据", "ETwo")):
        macro(f"AddrOk{key}", f"{rate(ph, 'addr', '对'):.0f}")
        macro(f"PriceOk{key}", f"{rate(ph, 'price', '对'):.0f}")
        macro(f"PriceErr{key}", f"{rate(ph, 'price', '错'):.0f}")
        macro(f"DishOk{key}", f"{rate(ph, 'dishes', '对'):.0f}")
        macro(f"AddrEmpty{key}", f"{rate(ph, 'addr', '空'):.0f}")
    e3 = h.get("E3", [])
    if e3:
        df3 = pd.DataFrame(e3)
        macro("SelfPriceAcc", f"{100 * df3['price_acc'].mean():.0f}")
        macro("SelfAddrAcc", f"{100 * df3['addr_acc'].mean():.0f}")
        cons = df3[df3["price_consistent"] == True]  # noqa: E712
        incons = df3[df3["price_consistent"] == False]  # noqa: E712
        macro("SelfPriceAccCons", f"{100 * cons['price_acc'].mean():.0f}" if len(cons) else "—")
        macro("SelfPriceAccIncons", f"{100 * incons['price_acc'].mean():.0f}" if len(incons) else "—")
        macro("SelfNCons", len(cons)); macro("SelfNIncons", len(incons))
    e4 = h.get("E4", {})
    if e4:
        macro("EfourN", e4.get("n", 0)); macro("EfourInCat", e4.get("in_catalog", 0)); macro("EfourAddrOk", e4.get("addr_ok", 0))
    v = h.get("verify", {})
    if v:
        macro("VerPassOne", f"{100 * v.get('E1_pass', 0):.0f}"); macro("VerPassTwo", f"{100 * v.get('E2_pass', 0):.0f}")
        macro("VerStreetOne", f"{100 * v.get('E1_street_known', 0):.0f}"); macro("VerPriceOne", f"{100 * v.get('E1_price_range', 0):.0f}")
    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    fields = [("地址", "addr", "对"), ("人均", "price", "对"), ("招牌菜", "dishes", "对")]
    x = np.arange(len(fields))
    w = 0.36
    a = [rate("E1盲测", f, lab) for _, f, lab in fields]
    b = [rate("E2有依据", f, lab) for _, f, lab in fields]
    ax.bar(x - w / 2, a, w, label="E1 盲测", color="#e74c3c")
    ax.bar(x + w / 2, b, w, label="E2 有依据", color="#27ae60")
    for i in range(len(fields)):
        ax.text(x[i] - w / 2, a[i] + 1, f"{a[i]:.0f}%", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, b[i] + 1, f"{b[i]:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [n for n, _, _ in fields])
    ax.set_ylim(0, 110)
    ax.set_ylabel("字段与核验参考一致的比例（%）")
    ax.set_title("盲测 vs 提供资料卡：地址 / 人均 / 招牌菜的准确率", fontsize=11)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_halluc.png", dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 事实核查
def tables_factcheck() -> None:
    p = OUT / "culture.json"
    if not p.exists():
        return
    c = json.loads(p.read_text(encoding="utf-8"))
    fc = c.get("factcheck", [])
    if not fc:
        return
    df = pd.DataFrame(fc)
    lines = []
    for mode in ("盲写", "有依据"):
        g = df[df["mode"] == mode]
        tot = g["n_claims"].sum()
        sup, uns, con = g["supported"].sum(), g["unsupported"].sum(), g["contradict"].sum()
        lines.append(f"{mode} & {len(g)} & {int(tot)} & {100 * sup / max(tot, 1):.0f} & {100 * uns / max(tot, 1):.0f} & {100 * con / max(tot, 1):.0f} \\\\")
        key = "Blind" if mode == "盲写" else "Ground"
        macro(f"FactSup{key}", f"{100 * sup / max(tot, 1):.0f}"); macro(f"FactUnsupported{key}", f"{100 * uns / max(tot, 1):.0f}"); macro(f"FactContra{key}", f"{100 * con / max(tot, 1):.0f}")
        macro(f"FactClaims{key}", int(tot))
    body = "\\begin{tabular}{@{}lccccc@{}}\n\\toprule 设置 & 菜品数 & 陈述条数 & 有依据（\\%） & 无依据（\\%） & 矛盾（\\%） \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write_tex("factcheck.tex", body)


# ------------------------------------------------------------------ 校验器
def tables_verify() -> None:
    p = OUT / "verify_eval.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    rows = []
    for phase in ("E1盲测", "E2有依据"):
        g = df[df.phase == phase]
        if g.empty:
            continue
        r = [f"{phase}"] + [f"{100 * g[c].mean():.0f}" for c in ("has_addr", "addr_city", "addr_street_known", "price_present", "price_range", "dishes_present", "pass")]
        rows.append(" & ".join(r) + " \\\\")
    body = ("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule 设置 & 有地址 & 含“开封” & 街道在词典 & 有价格 & 价格在 5--500 & 有招牌菜 & 全部通过 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_tex("verify.tex", body)



# ------------------------------------------------------------------ 画像表
def tables_personas() -> None:
    from src.personas import PERSONAS
    lines = []
    for p in PERSONAS:
        taste = "、".join(f"{k}{v:+.1f}" for k, v in p["taste"].items())
        lines.append(f"{p['id']} & {tex(p['name'])} & {p['budget']} & {'、'.join(p['avoid']) or '—'} & {'、'.join(p['meals'])} & {'是' if p.get('halal') else '—'} & {'是' if p.get('tourist') else '否'} & {tex(taste)} \\\\")
    body = ("\\begin{tabular}{@{}lp{2.4cm}cccccp{5.6cm}@{}}\n\\toprule 编号 & 画像 & 预算 & 忌口 & 场景 & 清真 & 游客 & 口味权重 \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write_tex("personas.tex", body)


def main() -> None:
    data = json.loads((config.PROCESSED / "dataset.json").read_text(encoding="utf-8"))
    tables_data(data)
    tables_rec(data)
    figures_rec()
    tables_route()
    tables_halluc()
    tables_factcheck()
    tables_verify()
    tables_personas()
    macro("TotalCost", "0")
    import glob as _g
    macro("NPersonas", 10); macro("NKolors", len(_g.glob(str(FIG / "kolors_*.jpg"))))
    cp = OUT / "culture.json"
    if cp.exists():
        c = json.loads(cp.read_text(encoding="utf-8"))
        macro("NDishIntro", len(c.get("dishes", {}))); macro("NAreaIntro", len(c.get("areas", {})))
    head = "% 由 src/report_tables.py 生成，勿手改\n"
    (config.REPORT / "macros.tex").write_text(head + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()) + "\n", encoding="utf-8")
    print("tables & macros written:", len(MACROS), "macros")


if __name__ == "__main__":
    main()
