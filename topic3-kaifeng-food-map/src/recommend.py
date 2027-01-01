"""个性化口味推荐：规则基线、向量（bge-m3）、向量+重排（bge-reranker）、纯 LLM 打分（GLM-Z1）、
融合（硬约束 + 向量召回 + 重排 + LLM 重排）与“融合 + 反网红化”，并在 10 个合成画像上做对照评估。
输出：data/outputs/rec_eval.csv、data/outputs/rec_top10.json、data/outputs/reasons/*.json。"""
from __future__ import annotations

import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, llm, tastes  # noqa: E402
from src.personas import PERSONAS  # noqa: E402

OUT = config.OUTPUTS
OUT.mkdir(parents=True, exist_ok=True)
EMB_CACHE = OUT / "embeddings.json"


# ---------------- 口味 / 场景 / 约束 ----------------
def store_meals(s: dict) -> set[str]:
    meals = set()
    for k in s.get("dish_keys") or []:
        meals.update(tastes.DISH_MEALS.get(k, []))
    cat = s["category"]
    if cat == "夜市摊":
        meals.add("夜宵")
    if cat == "汤馆早餐":
        meals.add("早餐")
    if cat == "特产":
        meals.add("伴手礼")
    if cat in ("老字号", "正餐"):
        meals.add("正餐")
    if cat == "小吃快餐":
        meals.update(["正餐", "早餐", "零食"])
    return meals


def taste_fit(s: dict, p: dict) -> float:
    w = p["taste"]
    st = s.get("taste") or {}
    num, den = 0.0, 0.0
    for d, wd in w.items():
        num += wd * st.get(d, 0)
        den += abs(wd) * 3
    return max(0.0, num / den) if den else 0.0


def violations(s: dict, p: dict) -> list[str]:
    """硬约束违反项：预算、忌口、清真、品类。"""
    v = []
    if s.get("price") and s["price"] > p["budget"]:
        v.append("预算")
    text = " ".join([s["name"], s.get("branch", "")] + s.get("dishes", []) + s.get("types", []) + s.get("signals", []))
    if re.search(r"清真|回民", " ".join([s["name"], s.get("branch", "")])) is None and re.search(r"清真|回民", " ".join(s.get("signals", []) + s.get("types", []))):
        pass
    for key in p.get("avoid", []):
        terms = tastes.AVOID_TERMS.get(key, []) + (["羊汤", "羊肉汤", "羊双肠", "羊蹄", "羊脑", "羊肉炕馍"] if key == "羊肉" else [])
        if key == "猪肉" and s.get("halal"):
            continue  # 清真店不卖猪肉
        for t in terms:
            if t in text:
                v.append(f"忌口:{key}")
                break
    if p.get("halal") and not s.get("halal"):
        v.append("非清真")
    if p.get("category") and s["category"] not in p["category"]:
        v.append("品类不符")
    return v


def gt_score(s: dict, p: dict) -> float:
    """属性真值：0 表示违反硬约束；否则 0.55*口味契合 + 0.25*场景契合 + 0.1*真实感 + 0.1*指定菜品命中。"""
    if violations(s, p):
        return 0.0
    tf = taste_fit(s, p)
    mf = 1.0 if (store_meals(s) & set(p["meals"])) else 0.0
    md = 1.0 if (not p.get("must_dish") or any(k in (s.get("dish_keys") or []) for k in p["must_dish"])) else 0.0
    return round(0.55 * tf + 0.25 * mf + 0.10 * s.get("authenticity", 0.5) + 0.10 * md, 4)


# ---------------- 向量 ----------------
def embed_texts(texts: list[str]) -> dict[str, list[float]]:
    cache = json.loads(EMB_CACHE.read_text(encoding="utf-8")) if EMB_CACHE.exists() else {}
    todo = [t for t in texts if t not in cache]
    if todo:
        client = llm.Client()
        vecs = client.embed(todo)
        for t, v in zip(todo, vecs):
            cache[t] = v
        EMB_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return {t: cache[t] for t in texts}


def cos(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ---------------- 文本工具 ----------------
def bigrams(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def rule_score(s: dict, p: dict) -> float:
    q = bigrams(p["query"])
    base = len(q & bigrams(s["doc"])) / max(len(q), 1)
    if "预算" in violations(s, p):
        base *= 0.3
    return base


LLM_PICK_PROMPT = """你是开封本地美食向导。根据下面每位用户的偏好，从候选门店里选出最合适的 10 家并打分（0–10，越高越合适），只输出 JSON 数组 [{{"id": "门店编号", "score": 0-10}}, ...]，按 score 从高到低，不要解释。

候选门店（编号 | 名称 | 品类 | 片区 | 人均元 | 招牌 | 标签）：
{stores}

用户偏好：{query}
"""

LLM_RERANK_PROMPT = """你是开封本地美食向导。下面是按向量召回得到的候选门店，请结合用户偏好重新排序：剔除明显不合适或违反用户要求的门店，只保留最合适的 {k} 家，并给每家的推荐理由（30 字内，必须引用门店资料里的招牌菜 / 价格 / 标签，不要编造资料里没有的信息）。
候选门店（编号 | 名称 | 品类 | 片区 | 人均元 | 招牌 | 标签 | 评分）：
{stores}

用户偏好：{query}

只输出 JSON 数组：[{{"id": "编号", "score": 0-10, "reason": "推荐理由"}}, ...]"""


def store_card(s: dict, full: bool = False) -> str:
    sig = "、".join(s.get("signals", [])[:3])
    d = "、".join(s.get("dishes", [])[:8]) if full else "、".join(s.get("dishes", [])[:6])
    price = f"{s['price']:.0f}" if s.get("price") else "?"
    rating = f"{s['rating']}({s['rating_count']})" if s.get("rating") else "无"
    return f"{s['id']} | {s['name']} | {s['category']} | {s['area']} | {price} | {d} | {sig} | {rating}"


def llm_rank(p: dict, stores: list[dict], tag: str, concurrency: int = 1) -> dict[str, dict]:
    """让 GLM-Z1 对给定门店打分（结果缓存到 data/outputs/llm_rec/）。"""
    d = OUT / "llm_rec"
    d.mkdir(parents=True, exist_ok=True)
    key = f"{tag}_{p['id']}"
    path = d / f"{key}.json"
    if path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
    else:
        prompt = LLM_PICK_PROMPT.format(stores="\n".join(store_card(s) for s in stores), query=p["query"])
        rec = {"key": key, **llm.Client(temperature=0.2, max_tokens=2500, timeout=150, max_retries=2).chat([{"role": "user", "content": prompt}])}
        if rec.get("ok"):
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    items = llm.extract_json(rec.get("content") or "") or []
    out = {}
    for it in items if isinstance(items, list) else []:
        try:
            out[str(it.get("id"))] = {"score": float(it.get("score", 0)), "reason": str(it.get("reason", ""))}
        except (TypeError, ValueError):
            continue
    return out


def llm_rerank(p: dict, cands: list[dict], k: int = 12) -> dict[str, dict]:
    return llm_rank(p, cands, "rerank", ) if False else _llm_rerank(p, cands, k)


def _llm_rerank(p: dict, cands: list[dict], k: int) -> dict[str, dict]:
    d = OUT / "llm_rec"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"rerank_{p['id']}.json"
    if path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
    else:
        prompt = LLM_RERANK_PROMPT.format(stores="\n".join(store_card(s, full=True) for s in cands), query=p["query"], k=k)
        rec = {"key": f"rerank_{p['id']}", **llm.Client(temperature=0.2, max_tokens=3500, timeout=150, max_retries=2).chat([{"role": "user", "content": prompt}])}
        if rec.get("ok"):
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    items = llm.extract_json(rec.get("content") or "") or []
    out = {}
    for it in items if isinstance(items, list) else []:
        try:
            out[str(it.get("id"))] = {"score": float(it.get("score", 0)), "reason": str(it.get("reason", ""))}
        except (TypeError, ValueError):
            continue
    return out


def norm01(scores: dict[str, float]) -> dict[str, float]:
    vals = list(scores.values())
    if not vals:
        return {}
    lo, hi = min(vals), max(vals)
    return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in scores.items()}


def main() -> None:
    data = json.loads((config.PROCESSED / "dataset.json").read_text(encoding="utf-8"))
    stores = data["stores"]
    by_id = {s["id"]: s for s in stores}
    # ---- 向量 ----
    texts = [s["doc"] for s in stores] + [p["query"] for p in PERSONAS]
    emb = embed_texts(texts)
    emb_s = {s["id"]: emb[s["doc"]] for s in stores}
    emb_p = {p["id"]: emb[p["query"]] for p in PERSONAS}
    # ---- 重排 ----
    rerank_scores: dict[str, dict[str, float]] = {}
    for p in PERSONAS:
        order = sorted(stores, key=lambda s: -cos(emb_p[p["id"]], emb_s[s["id"]]))[:25]
        res = llm.Client().rerank(p["query"], [s["doc"] for s in order])
        rerank_scores[p["id"]] = {order[r["index"]]["id"]: float(r["relevance_score"]) for r in res}
        print(f"rerank {p['id']} done", flush=True)
    # ---- LLM 基线与融合重排（并发） ----
    def work(p):
        base = llm_rank(p, stores, "all")
        # 融合候选：硬约束过滤 → 向量 top25 →（重排分已有）→ 取前 12 给 LLM 重排
        cands = [s for s in stores if not violations(s, p)]
        cands.sort(key=lambda s: -(0.5 * norm01({k: v for k, v in rerank_scores[p["id"]].items()}).get(s["id"], 0) + 0.5 * cos(emb_p[p["id"]], emb_s[s["id"]])))
        rr = _llm_rerank(p, cands[:12], 12)
        return p["id"], base, rr

    with ThreadPoolExecutor(max_workers=6) as pool:
        llm_out = {pid: (b, rr) for pid, b, rr in pool.map(work, PERSONAS)}
    # ---- 方法打分 ----
    pop = np.array([s["rating_count"] or 0 for s in stores], dtype=float)
    pop_p80 = float(np.percentile(pop[pop > 0], 80)) if (pop > 0).any() else 1.0

    def popularity(s: dict) -> float:
        c = s.get("rating_count") or 0
        return min(1.0, math.log1p(c) / math.log1p(max(pop_p80, 10)))

    methods = ["rule", "embed", "embed_rerank", "llm", "fusion", "fusion_anti"]
    rows = []
    top10 = {}
    reason_store = {}
    for p in PERSONAS:
        pid = p["id"]
        base, rr = llm_out[pid]
        rrk_n = norm01(rerank_scores[pid])
        all_ids = [s["id"] for s in stores]
        emb_sc = {s["id"]: cos(emb_p[pid], emb_s[s["id"]]) for s in stores}
        emb_n = norm01(emb_sc)
        base_n = norm01({k: v["score"] for k, v in base.items()}) if base else {}
        rr_n = norm01({k: v["score"] for k, v in rr.items()}) if rr else {}
        fused = {}
        for s in stores:
            sid = s["id"]
            if violations(s, p):
                continue
            sc = 0.40 * rrk_n.get(sid, 0.0) + 0.30 * emb_n.get(sid, 0.0) + 0.20 * rr_n.get(sid, 0.0) + 0.10 * s.get("authenticity", 0.5) / 1.0 * 0.0 + 0.10 * s.get("authenticity", 0.5)
            fused[sid] = sc
        # 反网红化：压低高热度店、给长尾与“非景区”加分，并做片区多样性约束
        fused_anti = {}
        for sid, sc in fused.items():
            s = by_id[sid]
            pen = 0.22 * popularity(s)
            novelty = 0.06 * (1 - popularity(s))
            scenic_pen = 0.08 * s.get("scenic", 0.0) if not p.get("tourist") else 0.0
            auth_bonus = 0.05 * (s.get("authenticity", 0.5) - 0.5) * (1 + p.get("authentic", 0))
            fused_anti[sid] = sc - pen + novelty - scenic_pen + auth_bonus
        def diversify(scores: dict[str, float], k: int = 10) -> list[str]:
            order = sorted(scores, key=lambda x: -scores[x])
            out, per_area = [], {}
            for sid in order:
                a = by_id[sid]["area"]
                if len(out) < k and per_area.get(a, 0) < 3:
                    out.append(sid)
                    per_area[a] = per_area.get(a, 0) + 1
            for sid in order:
                if len(out) < k and sid not in out:
                    out.append(sid)
            return out

        def topk(scores: dict[str, float], k: int = 10, restrict: list[str] | None = None) -> list[str]:
            pool_ = [s for s in (restrict or all_ids) if s in scores]
            return sorted(pool_, key=lambda x: -scores[x])[:k]

        llm_all = {sid: v["score"] for sid, v in base.items()}
        method_scores = {
            "rule": {s["id"]: rule_score(s, p) for s in stores},
            "embed": {s["id"]: emb_n[s["id"]] for s in stores},
            "embed_rerank": {s["id"]: 0.5 * rrk_n.get(s["id"], 0.0) + 0.5 * emb_n[s["id"]] for s in stores},
            "llm": {s["id"]: llm_all.get(s["id"], 0.0) for s in stores},
            "fusion": fused,
            "fusion_anti": fused_anti,
        }
        for m in methods:
            sc = method_scores[m]
            if m == "fusion_anti":
                d10 = diversify(sc, 10)
                ranked = d10 + [x for x in sorted(sc, key=lambda k: -sc[k]) if x not in d10]
            else:
                ranked = topk(sc, 10)
            ranked = ranked[:10]
            rels = np.array([gt_score(by_id[x], p) for x in ranked])
            ideal = sorted([gt_score(s, p) for s in stores], reverse=True)[:10]
            dcg = float(np.sum((2 ** rels - 1) / np.log2(np.arange(2, len(rels) + 2))))
            idcg = float(np.sum((2 ** np.array(ideal) - 1) / np.log2(np.arange(2, len(ideal) + 2)))) or 1.0
            top = ranked[:10]
            viol_b = sum(1 for x in top if "预算" in violations(by_id[x], p))
            viol_a = sum(1 for x in top if any(v.startswith("忌口") or v in ("非清真", "品类不符") for v in violations(by_id[x], p)))
            rows.append({"persona": pid, "method": m, "ndcg10": round(dcg / idcg, 4), "gt_mean10": round(float(rels.mean()), 4), "rel10": int((rels >= 0.5).sum()),
                         "budget_viol": viol_b, "avoid_viol": viol_a, "auth10": round(float(np.mean([by_id[x]["authenticity"] for x in top])), 3),
                         "areas10": len({by_id[x]["area"] for x in top}),
                         "pop_share10": round(sum(1 for x in top if (by_id[x].get("rating_count") or 0) > pop_p80) / max(len(top), 1), 3),
                         "price_mean10": round(float(np.mean([by_id[x]["price"] or 0 for x in top])), 1)})
            if m in ("fusion", "fusion_anti") and m == "fusion_anti":
                top10[pid] = [{"id": x, "name": by_id[x]["name"], "score": round(sc[x], 4), "gt": gt_score(by_id[x], p), "reason": (rr.get(x) or base.get(x) or {}).get("reason", "")} for x in top]
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rec_eval.csv", index=False, encoding="utf-8")
    (OUT / "rec_top10.json").write_text(json.dumps({"personas": PERSONAS, "top10": top10}, ensure_ascii=False, indent=1), encoding="utf-8")
    agg = df.groupby("method")[["ndcg10", "gt_mean10", "rel10", "budget_viol", "avoid_viol", "auth10", "areas10", "pop_share10"]].mean().round(3)
    print(agg.to_string())


if __name__ == "__main__":
    main()
