"""技能统计与聚类：以主实验（开源大模型 + 触发词提示）在全量语料上的抽取结果为基础。

产出 data/outputs/analysis/ 下的统计表（CSV），图由 src/visualize.py 绘制。
聚类有两路：
  1) 技能共现网络 + Louvain 社区发现：哪些技能总是被一起要求；
  2) JD × 技能 矩阵上的 KMeans：把 JD 分成若干"技能画像"，再与模型给出的岗位类别对照。
另外统计 AI / 大模型相关表述的出现频率，以及正则基线与大模型在技能频率上的差异。
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.stats import spearmanr

from src.evaluate import split_skills
from src.extract_llm import ROLES
from src.taxonomy import load_taxonomy, normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs" / "analysis"
MIN_SKILL_DF = 3          # 进入聚类、网络的技能至少出现在多少条 JD 里
NET_MIN_DF = 8            # 共现网络里的节点至少出现多少次
NET_MIN_PAIR = 4          # 共现网络里的边至少共同出现多少次
NET_MIN_LIFT = 1.2        # 且提升度要大于 1（排除仅仅因为两者都很常见而共现）
# AI 相关表述的判定用正则。安全、运维类 JD 里的 "agent" 多指监控/终端 Agent 程序，"mcp" 也可能是
# 微软的旧认证，所以这两个词只有在同一句里出现大模型类线索词时才计数；"红队"同理需要带"模型"。
AI_CUES = r"大模型|llm|large language model|gpt|基础模型|预训练模型|生成式|aigc|prompt|提示词|智能体|rag(?![a-z])|人工智能"
AI_PATTERNS = {
    "大模型 / LLM": ("sentence", r"大模型|llm|large language model|gpt|基础模型|预训练模型|qwen|通义千问|文心|豆包|deepseek"),
    "生成式 AI / AIGC": ("sentence", r"生成式|aigc|genai|generative ai|文生图|文生视频"),
    "提示工程 / Agent / RAG": ("agent", r"prompt|提示词|提示工程|智能体|rag(?![a-z])|检索增强|function call",
                               r"agent(?![a-z])|mcp(?![a-z])"),
    "机器学习 / 深度学习": ("text", r"机器学习|深度学习|machine learning|deep learning|神经网络|模型训练|模型微调|微调模型|fine-?tun|transformer|算法工程"),
    "数据 / 算力 / MLOps": ("text", r"mlops|模型部署|推理加速|推理服务|向量数据库|gpu|cuda|算力|训练集群"),
    "AI 安全 / 治理": ("text", r"ai安全|人工智能安全|大模型安全|模型安全|算法安全|提示注入|prompt注入|越狱|jailbreak|ai治理|模型评测|模型评估|模型.{0,6}红队|红队.{0,6}(大模型|模型)"),
    "泛 AI（人工智能 / AIOps）": ("text", r"人工智能|ai(?![a-z])|aiops|智能化"),
}
LLM_SENTENCE = re.compile(r"大模型|llm|large language model|gpt|智能体|生成式|aigc|prompt|提示词")


def load_main(tag: str) -> pd.DataFrame:
    meta = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv")
    pred = pd.read_csv(ROOT / "data" / "outputs" / f"llm_pred_{tag}.csv")
    df = meta.merge(pred[["jd_id", "role", "education", "exp_class", "skills"]], on="jd_id", how="inner")
    df["skill_set"] = df.skills.map(split_skills)
    df["role"] = df.role.fillna("未解析").astype(str)
    return df


def role_counts(df: pd.DataFrame, by: str) -> pd.DataFrame:
    return (df.groupby(["role", by]).size().unstack(fill_value=0)
            .reindex([r for r in ROLES if r in set(df.role)]).assign(total=lambda t: t.sum(axis=1)).reset_index())


def skill_frequency(df: pd.DataFrame, taxonomy) -> pd.DataFrame:
    n = len(df)
    roles = [r for r in ROLES if r in set(df.role)]
    rows = []
    for s in taxonomy.skills:
        has = df.skill_set.map(lambda xs: s.id in xs)
        if not has.any():
            continue
        row = {"skill": s.id, "name": s.name, "category": s.category, "n_jds": int(has.sum()), "share": has.mean()}
        for rt in ("校招", "实习", "社招"):
            sub = df.recruit_type == rt
            row[f"n_{rt}"] = int((has & sub).sum())
        for r in roles:
            row[f"n_{r}"] = int((has & (df.role == r)).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_jds", ascending=False).reset_index(drop=True)


def category_by_role(df: pd.DataFrame, taxonomy) -> pd.DataFrame:
    cats = list(taxonomy.categories)
    rows = []
    for r, group in df.groupby("role"):
        row = {"role": r, "n_jds": len(group)}
        for c in cats:
            ids = {s.id for s in taxonomy.skills if s.category == c}
            row[c] = group.skill_set.map(lambda xs: bool(xs & ids)).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("role").reindex([r for r in ROLES if r in set(df.role)]).reset_index()


def matrix(df: pd.DataFrame, skill_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    present = [s for s in skill_ids if df.skill_set.map(lambda xs: s in xs).any()]
    arr = np.array([[1 if s in xs else 0 for s in present] for xs in df.skill_set], dtype=np.int8)
    return arr, present


def cooccurrence_network(df: pd.DataFrame, taxonomy) -> tuple[pd.DataFrame, pd.DataFrame, nx.Graph]:
    freq = skill_frequency(df, taxonomy).set_index("skill")
    nodes = [s for s in freq.index if freq.loc[s, "n_jds"] >= NET_MIN_DF
             and taxonomy.by_id[s].category not in ("cert", "soft")]
    counts = Counter()
    for xs in df.skill_set:
        for a, b in itertools.combinations(sorted(xs), 2):
            if a in nodes and b in nodes:
                counts[(a, b)] += 1
    n = len(df)
    edges = []
    for (a, b), c in counts.items():
        if c < NET_MIN_PAIR:
            continue
        lift = c * n / (freq.loc[a, "n_jds"] * freq.loc[b, "n_jds"])
        if lift >= NET_MIN_LIFT:
            edges.append({"a": a, "b": b, "count": c, "lift": lift})
    edges = pd.DataFrame(edges).sort_values("count", ascending=False)
    graph = nx.Graph()
    for s in nodes:
        graph.add_node(s, n=freq.loc[s, "n_jds"], name=taxonomy.by_id[s].name, category=taxonomy.by_id[s].category)
    for e in edges.itertuples():
        graph.add_edge(e.a, e.b, weight=int(e.count), lift=float(e.lift))
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return edges, freq.loc[list(graph.nodes)], graph


def communities(graph: nx.Graph, df: pd.DataFrame, taxonomy) -> tuple[pd.DataFrame, dict[str, int], float]:
    comms = nx.community.louvain_communities(graph, weight="weight", seed=0)
    comms.sort(key=lambda c: -sum(graph.nodes[s]["n"] for s in c))
    mod = nx.community.modularity(graph, comms, weight="weight")
    membership = {s: i for i, c in enumerate(comms) for s in c}
    rows = []
    for i, c in enumerate(comms):
        members = sorted(c, key=lambda s: -graph.nodes[s]["n"])
        jd_in = df[df.skill_set.map(lambda xs: bool(xs & c))]
        top_roles = jd_in.role.value_counts(normalize=True).head(3)
        rows.append({
            "community": i, "size": len(c), "members": "、".join(taxonomy.by_id[s].name for s in members[:10]),
            "full_members": "、".join(taxonomy.by_id[s].name for s in members),
            "member_ids": ",".join(members),
            "core_skills": "、".join(f"{taxonomy.by_id[s].name}({graph.nodes[s]['n']})" for s in members[:5]),
            "categories": "、".join(sorted({taxonomy.by_id[s].category for s in c})),
            "n_jds_touching": len(jd_in),
            "top_roles": "；".join(f"{r} {v:.0%}" for r, v in top_roles.items()),
            "recruit_mix": "；".join(f"{k} {v}" for k, v in jd_in.recruit_type.value_counts().items()),
        })
    return pd.DataFrame(rows), membership, mod


def kmeans_archetypes(df: pd.DataFrame, taxonomy, k_max: int = 10) -> dict:
    tech = taxonomy.technical_ids()
    arr, skills = matrix(df, tech)
    keep = arr.sum(axis=0) >= MIN_SKILL_DF
    arr, skills = arr[:, keep], [s for s, k in zip(skills, keep) if k]
    selection = []
    models = {}
    for k in range(3, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(arr)
        models[k] = model
        selection.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(arr, model.labels_)})
    selection = pd.DataFrame(selection)
    best = int(selection.sort_values("silhouette", ascending=False).iloc[0].k)
    labels = models[best].labels_
    roles = df.role.tolist()
    rows = []
    for c in range(best):
        mask = labels == c
        share = arr[mask].mean(axis=0)
        top = np.argsort(-share)[:8]
        sub = df[mask]
        rows.append({
            "cluster": c, "n_jds": int(mask.sum()),
            "top_skills": "｜".join(f"{taxonomy.by_id[skills[i]].name}({share[i]:.0%})" for i in top if share[i] > 0),
            "top_roles": "；".join(f"{r} {v:.0%}" for r, v in sub.role.value_counts(normalize=True).head(3).items()),
            "recruit_mix": "；".join(f"{k} {v}" for k, v in sub.recruit_type.value_counts().items()),
            "top_education": "；".join(f"{k} {v}" for k, v in sub.education.value_counts().head(2).items()),
            "mean_skills": float(arr[mask].sum(axis=1).mean()),
        })
    profile = pd.DataFrame(rows).sort_values("n_jds", ascending=False)
    contingency = (pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(roles, name="role"))
                   .reindex(columns=[r for r in ROLES if r in set(roles)], fill_value=0).reset_index())
    coords = PCA(n_components=2, random_state=0).fit_transform(arr)
    embedding = df[["jd_id", "title", "role", "recruit_type"]].copy()
    embedding["cluster"] = labels
    embedding[["x", "y"]] = coords
    return {"selection": selection, "k": best, "profile": profile, "contingency": contingency,
            "ari": adjusted_rand_score(roles, labels), "embedding": embedding, "skills": skills}


def association_rules(df: pd.DataFrame, taxonomy, min_support: int = 5, min_df: int = 6) -> pd.DataFrame:
    freq = skill_frequency(df, taxonomy).set_index("skill")
    ids = [s for s in freq.index if freq.loc[s, "n_jds"] >= min_df and taxonomy.by_id[s].category not in ("cert", "soft")]
    n = len(df)
    has = {s: df.skill_set.map(lambda xs: s in xs).values for s in ids}
    rows = []
    for a, b in itertools.permutations(ids, 2):
        both = int((has[a] & has[b]).sum())
        if both < min_support:
            continue
        na, nb = int(has[a].sum()), int(has[b].sum())
        rows.append({"a": a, "a_name": taxonomy.by_id[a].name, "b": b, "b_name": taxonomy.by_id[b].name,
                     "support": both / n, "confidence": both / na, "lift": both * n / (na * nb)})
    return pd.DataFrame(rows).sort_values("lift", ascending=False)


def ai_mentions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    texts = df.text.map(normalize)
    sentences = texts.map(lambda t: [s for s in re.split(r"[。；;\n]", t) if s.strip()])

    def group_hit(mode: str, pattern: str, cued: str | None = None) -> pd.Series:
        if mode == "text":
            return texts.map(lambda t: bool(re.search(pattern, t)))
        if mode == "sentence":
            return sentences.map(lambda ss: any(re.search(pattern, s) for s in ss))
        # "agent" / "mcp"：同一句里要有大模型类线索词才算
        return sentences.map(lambda ss: any(re.search(cued, s) and re.search(AI_CUES, s) for s in ss))

    plain = group_hit("sentence", AI_PATTERNS["提示工程 / Agent / RAG"][1])
    hits = {name: group_hit(*spec) for name, spec in AI_PATTERNS.items() if spec[0] != "agent"}
    hits["提示工程 / Agent / RAG"] = plain | group_hit("agent", *AI_PATTERNS["提示工程 / Agent / RAG"][1:])
    hits["任意 AI 相关表述（以上任一）"] = pd.concat(hits.values(), axis=1).any(axis=1)
    rows = []
    for name, hit in hits.items():
        row = {"pattern": name, "n_jds": int(hit.sum()), "share": hit.mean()}
        for rt in ("校招", "实习", "社招"):
            row[f"share_{rt}"] = hit[df.recruit_type == rt].mean()
        for r in ROLES:
            sub = df.role == r
            if sub.any():
                row[f"share_{r}"] = hit[sub].mean()
                row[f"n_{r}"] = int((hit & sub).sum())
        rows.append(row)
    overall = pd.DataFrame(rows)
    by_role = pd.DataFrame([{"role": r, "n_jds": int((df.role == r).sum()),
                             **{name: hits[name][df.role == r].mean() for name in hits}}
                            for r in ROLES if (df.role == r).any()])
    by_type = pd.DataFrame([{"recruit_type": rt, "n_jds": int((df.recruit_type == rt).sum()),
                             **{name: hits[name][df.recruit_type == rt].mean() for name in hits}}
                            for rt in ("校招", "实习", "社招")])
    by_source = pd.DataFrame([{"source": src, "n_jds": int((df.source == src).sum()),
                               **{name: hits[name][df.source == src].mean() for name in hits}}
                              for src in sorted(df.source.unique())])
    examples = []
    for r in df.itertuples():
        for sent in re.split(r"[。；;\n]", str(r.text)):
            if LLM_SENTENCE.search(normalize(sent)) and 8 <= len(sent.strip()) <= 160:
                examples.append({"jd_id": r.jd_id, "title": r.title, "role": r.role, "recruit_type": r.recruit_type,
                                 "sentence": sent.strip()})
    return overall, by_role, by_type, by_source, pd.DataFrame(examples).drop_duplicates("sentence")


def requirement_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    edu_order = ["不限", "大专", "本科", "硕士", "博士", "未提及"]
    exp_order = ["不限", "应届/在校", "1-3年", "3-5年", "5年以上", "未提及"]
    roles = [r for r in ROLES if r in set(df.role)]
    edu = (pd.crosstab(df.role, df.education).reindex(roles)
           .reindex(columns=[e for e in edu_order if e in set(df.education)], fill_value=0))
    exp = (pd.crosstab(df.role, df.exp_class).reindex(roles)
           .reindex(columns=[e for e in exp_order if e in set(df.exp_class)], fill_value=0))
    social = df[(df.recruit_type == "社招") & df.salary_min_k.notna()]
    salary = (social.assign(mid=(social.salary_min_k + social.salary_max_k) / 2).groupby("role")
              .agg(n_salary=("jd_id", "size"), min_median=("salary_min_k", "median"),
                   max_median=("salary_max_k", "median"), mid_median=("mid", "median")).reset_index())
    salary_all = (df.assign(mid=(df.salary_min_k + df.salary_max_k) / 2).groupby("recruit_type")
                  .agg(n_salary=("jd_id", "size"), n_with_salary=("salary_min_k", "count"),
                       mid_median=("mid", "median")).reset_index())
    return {"education_by_role": edu.reset_index(), "experience_by_role": exp.reset_index(),
            "salary_by_role": salary, "salary_by_recruit_type": salary_all}


def regex_vs_llm(df: pd.DataFrame, taxonomy) -> pd.DataFrame:
    regex = pd.read_csv(ROOT / "data" / "outputs" / "regex_pred.csv")
    regex_hits = {s.id: regex.skills.map(lambda xs: s.id in split_skills(xs)) for s in taxonomy.skills}
    llm_hits = {s.id: df.skill_set.map(lambda xs: s.id in xs) for s in taxonomy.skills}
    rows = []
    for s in taxonomy.skills:
        rows.append({"skill": s.id, "name": s.name, "category": s.category,
                     "n_regex": int(regex_hits[s.id].sum()), "n_llm": int(llm_hits[s.id].sum()),
                     "n_both": int((regex_hits[s.id].values & llm_hits[s.id].values).sum())})
    out = pd.DataFrame(rows)
    out["diff"] = out.n_regex - out.n_llm
    return out.reindex(out["diff"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def pipeline_agreement(main_tag: str, df: pd.DataFrame, taxonomy, others=("regex", "qwen9b_hints", "hybrid9b_keeponly", "hybrid27b_keeponly")) -> pd.DataFrame:
    """不同抽取方案在全量语料上的结果有多一致：技能频率的秩相关、前 15 项技术技能的重合数、
    逐条 JD 技能集合的 Jaccard、岗位类别一致率。用来回答"换成小模型方案，统计结论会不会变"。"""
    main_counts = {s.id: int(df.skill_set.map(lambda xs: s.id in xs).sum()) for s in taxonomy.skills}
    is_tech = {s.id: s.category not in ("cert", "soft") for s in taxonomy.skills}
    top_main = {k for k in sorted(main_counts, key=lambda k: -main_counts[k]) if is_tech[k]}
    top15_main = set(sorted(top_main, key=lambda k: -main_counts[k])[:15])
    rows = [{"pipeline": main_tag, "skills_per_jd": round(float(df.skill_set.map(len).mean()), 2),
             "ai_security_jds": main_counts["ai_security"], "n_skills_observed": sum(1 for v in main_counts.values() if v)}]
    for tag in others:
        path = ROOT / "data" / "outputs" / ("regex_pred.csv" if tag == "regex" else f"llm_pred_{tag}.csv")
        if not path.exists():
            continue
        pred = pd.read_csv(path)
        merged = df[["jd_id", "skill_set"]].merge(pred[["jd_id", "skills"]], on="jd_id", how="inner")
        if len(merged) != len(df):                    # 没有覆盖全量语料的运行不比较
            continue
        sets = merged.skills.map(split_skills)
        counts = {s.id: int(sets.map(lambda xs: s.id in xs).sum()) for s in taxonomy.skills}
        top = [k for k in sorted(counts, key=lambda k: -counts[k]) if is_tech[k]]
        jaccard = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in zip(merged.skill_set, sets)]
        roles = df[["jd_id", "role"]].merge(pred[["jd_id", "role"]].rename(columns={"role": "role_other"}), on="jd_id")
        rows.append({"pipeline": tag, "skills_per_jd": round(float(sets.map(len).mean()), 2),
                     "spearman_vs_main": round(float(spearmanr(list(main_counts.values()), list(counts.values())).statistic), 3),
                     "top15_overlap_vs_main": len(top15_main & set(top[:15])), "mean_jaccard_vs_main": round(float(np.mean(jaccard)), 3),
                     "ai_security_jds": counts["ai_security"], "n_skills_observed": sum(1 for v in counts.values() if v),
                     "role_agreement_vs_main": round(float((roles.role == roles.role_other.fillna("未解析")).mean()), 3)
                     if "role" in pred.columns else None})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="技能统计与聚类")
    parser.add_argument("--main", default="qwen27b_hints")
    args = parser.parse_args()
    taxonomy = load_taxonomy()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_main(args.main)
    save = lambda frame, name: frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")   # noqa: E731

    freq = skill_frequency(df, taxonomy)
    overview = pd.DataFrame([
        {"metric": "JD 总数", "value": len(df)},
        {"metric": "来源", "value": "；".join(f"{k} {v}" for k, v in df.source.value_counts().items())},
        {"metric": "招聘类型", "value": "；".join(f"{k} {v}" for k, v in df.recruit_type.value_counts().items())},
        {"metric": "相关度家族", "value": "；".join(f"{k} {v}" for k, v in df.scope_family.value_counts().items())},
        {"metric": "公司数（化名去重）", "value": df.company_alias.nunique()},
        {"metric": "城市数", "value": df.city.nunique()},
        {"metric": "正文长度中位数（字符）", "value": int(df.text_len.median())},
        {"metric": "平均每条技能数（模型）", "value": round(df.skill_set.map(len).mean(), 2)},
        {"metric": "技能词表大小", "value": len(taxonomy.skills)},
        {"metric": "至少出现一次的技能数", "value": int((freq.n_jds > 0).sum())},
    ])
    save(overview, "corpus_overview")
    save(role_counts(df, "recruit_type"), "role_by_recruit_type")
    save(role_counts(df, "scope_family"), "role_by_scope_family")
    save(role_counts(df, "source"), "role_by_source")
    city = df.city.fillna("未标注").value_counts().rename_axis("city").reset_index(name="n_jds")
    save(city, "city")
    industry = df.company_industry.fillna("未标注").value_counts().rename_axis("industry").reset_index(name="n_jds")
    save(industry, "industry")

    save(freq, "skill_frequency")
    save(freq[freq.category.isin(["cert", "soft"])], "skill_frequency_cert_soft")
    save(category_by_role(df, taxonomy), "category_by_role")

    edges, nodes, graph = cooccurrence_network(df, taxonomy)
    save(edges, "cooccurrence_edges")
    save(nodes.reset_index(), "cooccurrence_nodes")
    comm, membership, modularity = communities(graph, df, taxonomy)
    save(comm, "communities")

    km = kmeans_archetypes(df, taxonomy)
    save(km["selection"], "kmeans_selection")
    save(km["profile"], "kmeans_profile")
    save(km["contingency"], "kmeans_vs_role")
    save(km["embedding"], "kmeans_embedding")
    rules = association_rules(df, taxonomy)
    save(rules.head(30), "association_rules_top")

    ai, ai_role, ai_type, ai_source, examples = ai_mentions(df)
    save(ai, "ai_mentions")
    save(ai_role, "ai_mentions_by_role")
    save(ai_type, "ai_mentions_by_recruit_type")
    save(ai_source, "ai_mentions_by_source")
    save(examples, "ai_mention_sentences")

    for name, frame in requirement_tables(df).items():
        save(frame, name)
    save(regex_vs_llm(df, taxonomy), "regex_vs_llm_frequency")
    agreement = pipeline_agreement(args.main, df, taxonomy)
    save(agreement, "pipeline_agreement")

    summary = {
        "jds": int(len(df)), "skills_in_taxonomy": len(taxonomy.skills),
        "skills_observed": int((freq.n_jds > 0).sum()),
        "role_distribution": df.role.value_counts().to_dict(),
        "top_skills": freq.head(15)[["name", "n_jds", "category"]].values.tolist(),
        "network": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                    "communities": int(len(comm)), "modularity": round(float(modularity), 3)},
        "kmeans": {"k": km["k"], "ari_vs_role": round(float(km["ari"]), 3),
                   "best_silhouette": round(float(km["selection"].silhouette.max()), 3)},
        "ai_any_share": float(ai.iloc[0]["share"]),
        "ai_patterns": ai.set_index("pattern")["share"].round(3).to_dict(),
        "n_ai_sentences": int(len(examples)),
        "pipeline_agreement": agreement.set_index("pipeline").to_dict("index"),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(comm[["community", "size", "members", "n_jds_touching", "top_roles"]].to_string(index=False))
    print(f"\nKMeans k={km['k']}  ARI={km['ari']:.3f}\n", km["profile"].to_string(index=False))
    print("\n", km["contingency"].to_string(index=False))


if __name__ == "__main__":
    main()
