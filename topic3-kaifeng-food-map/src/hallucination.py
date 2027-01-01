"""幻觉风险实验（全部用免费的 GLM-Z1）：
E1 盲测：只给店名，让模型凭记忆写地址 / 人均 / 招牌菜 → 与核验后的参考值比对；
E2 有依据：把核验资料卡一起给模型，同样的字段 → 错误率应显著下降；
E3 自洽性：同一店名盲测采样 4 次，字段一致率作为不确定性信号，并与错误率对照；
E4 名单式生成：自由推荐 15 家店 → 店名是否在册、地址是否正确（编造率）。
另附校验器（verify_record）：价格范围 / 街道词典 / 地理编码 / 字段完整性，对 E1、E2 输出分别打分。
结果：data/outputs/halluc_results.json、halluc_eval.csv、verify_eval.csv。"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, llm  # noqa: E402
from src.build_dataset import street_of  # noqa: E402
from src.geocode import haversine  # noqa: E402

OUT = config.OUTPUTS / "halluc"
OUT.mkdir(parents=True, exist_ok=True)


def ref_street(s: dict) -> str:
    st = street_of(s["address"])
    return st


def overlap2(a: str, b: str) -> bool:
    a, b = re.sub(r"\s", "", a or ""), re.sub(r"\s", "", b or "")
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    return any(a[i:i + 2] in b for i in range(len(a) - 1)) or any(b[i:i + 2] in a for i in range(len(b) - 1))


def check_addr(gen: str, s: dict, streets: set[str]) -> str:
    """用 OSM 街道词典比对生成地址与参考地址：命中同一街道=对；命中别的街道=串街；有小街巷字样但不在词典=编造；无=空。"""
    if not gen or str(gen).strip().lower() in ("null", "none", "未知", "不清楚"):
        return "空"
    gen = str(gen)
    ref_hits = {n for n in streets if n in (s.get("address") or "")}
    gen_hits = {n for n in streets if n in gen}
    if ref_hits & gen_hits:
        return "对"
    if gen_hits:
        return "错(串街)"
    return "编造" if re.search(r"[街路巷号]", gen) else "空"


def check_price(gen, s: dict) -> str:
    if gen in (None, "", "null"):
        return "空"
    try:
        p = float(gen)
    except (TypeError, ValueError):
        return "错"
    ref = s.get("price")
    if not ref:
        return "无参考"
    return "对" if abs(p - ref) / ref <= 0.30 else "错"


def check_dishes(gen, s: dict) -> str:
    if not gen:
        return "空"
    ref = s.get("dishes") or []
    if not ref:
        return "无参考"
    hit = sum(1 for g in gen if any(overlap2(g, r) for r in ref))
    return "对" if hit >= 1 else "错"


def batch_prompt(stores: list[dict], grounded: bool) -> str:
    if grounded:
        cards = "\n".join(f"{s['name']}（{s['category']}，{s['area']}）：资料卡：地址 {s['address']}；人均 {s['price'] if s['price'] else '暂无'} 元；招牌菜 {'、'.join(s['dishes'][:8])}" for s in stores)
        head = "下面给出若干开封餐饮门店的资料卡。请**只根据资料卡**，为每家店输出 JSON：{\"name\": 店名, \"address\": 地址（照资料卡）, \"price\": 人均价格数字（照资料卡；资料卡没有就写 null）, \"dishes\": [招牌菜（照资料卡）]}。资料卡里没有的信息写 null，不要补充资料卡以外的内容。"
    else:
        cards = "、".join(s["name"] for s in stores)
        head = "请凭你的知识介绍下面这些开封的餐饮门店（只输出 JSON 数组，每家一条）：{\"name\": 店名, \"address\": 详细地址（没有就写 null）, \"price\": 人均价格数字（没有就写 null）, \"dishes\": [招牌菜 1-3 个]}。不知道的字段写 null，不要编造。"
    return f"{head}\n门店：{cards}\n只输出 JSON 数组。"


def run_batches(tag: str, stores: list[dict], grounded: bool, extra: str = "") -> list[dict]:
    out = []
    size = 5
    batches = [stores[i:i + size] for i in range(0, len(stores), size)]

    def work(args):
        bi, b = args
        key = f"{tag}_{bi:02d}{extra}"
        path = OUT / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
        else:
            rec = {"key": key, **llm.Client(temperature=0.4 if not grounded else 0.0, max_tokens=2500).chat([{"role": "user", "content": batch_prompt(b, grounded)}])}
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        items = llm.extract_json(rec.get("content") or "") or []
        return bi, b, items if isinstance(items, list) else []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for bi, b, items in pool.map(work, list(enumerate(batches))):
            by_name = {str(it.get("name", "")): it for it in items if isinstance(it, dict)}
            for s in b:
                it = by_name.get(s["name"]) or next((it for k, it in by_name.items() if overlap2(k, s["name"])), {})
                out.append({"id": s["id"], "name": s["name"], "gen": it, "grounded": grounded, **({"extra": extra} if extra else {})})
    return out


def verify_record(rec: dict, streets: set[str]) -> dict:
    """校验器：返回各项检查是否通过。"""
    g = rec.get("gen") or {}
    addr = str(g.get("address") or "")
    price = g.get("price")
    dishes = g.get("dishes") or []
    try:
        pnum = float(price) if price not in (None, "", "null") else None
    except (TypeError, ValueError):
        pnum = -1
    return {"has_addr": bool(addr and addr.lower() not in ("null", "none")), "addr_city": ("开封" in addr) if addr else False,
            "addr_street_known": any(n in addr for n in streets) if addr else False,
            "price_range": (pnum is not None and 5 <= pnum <= 500), "price_present": pnum is not None,
            "dishes_present": bool(dishes), "pass": bool(addr and any(n in addr for n in streets) and pnum is not None and 5 <= pnum <= 500 and dishes)}


def main() -> None:
    data = json.loads((config.PROCESSED / "dataset.json").read_text(encoding="utf-8"))
    stores = data["stores"]
    streets = set(json.loads((config.RAW / "osm" / "streets.json").read_text(encoding="utf-8")))
    ref = [s for s in stores if s.get("price") and len(s.get("dishes") or []) >= 2][:20]
    print("reference stores:", len(ref))
    e1 = run_batches("blind", ref, grounded=False)
    e2 = run_batches("ground", ref, grounded=True)
    # E3 自洽性：6 家 × 4 次
    e3_stores = ref[:4]
    e3 = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(lambda st: (st, [r for k in range(3) for r in run_batches("self", [st], grounded=False, extra=f"_{st['id']}_k{k}")]), e3_stores))
    for st, rows in res:
        e3.extend(rows)
    # E4 名单式
    e4 = []
    for k in range(2):
        key = f"list_{k}"
        path = OUT / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
        else:
            prompt = "请列出开封最值得吃的 15 家店（只输出 JSON 数组）：{\"name\": 店名, \"address\": 地址, \"price\": 人均价格数字}。"
            rec = {"key": key, **llm.Client(temperature=0.7, max_tokens=2500).chat([{"role": "user", "content": prompt}])}
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        items = llm.extract_json(rec.get("content") or "") or []
        e4.append(items if isinstance(items, list) else [])
    # ---- 评估 ----
    def eval_rows(rows, label):
        out = []
        for r in rows:
            s = next(x for x in stores if x["id"] == r["id"])
            g = r.get("gen") or {}
            out.append({"phase": label, "id": r["id"], "name": r["name"], "addr": check_addr(str(g.get("address") or ""), s, streets), "price": check_price(g.get("price"), s),
                        "dishes": check_dishes(g.get("dishes"), s), "gen": json.dumps(g, ensure_ascii=False)[:300]})
        return out

    rows = eval_rows(e1, "E1盲测") + eval_rows(e2, "E2有依据")
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(config.OUTPUTS / "halluc_eval.csv", index=False, encoding="utf-8")
    # E3 自洽性
    cons = []
    for r in e3:
        s = next(x for x in stores if x["id"] == r["id"])
        cons.append({"id": r["id"], "name": r["name"], "addr": check_addr(str((r.get("gen") or {}).get("address") or ""), s, streets), "price": check_price((r.get("gen") or {}).get("price"), s),
                     "dishes": check_dishes((r.get("gen") or {}).get("dishes"), s), "gen_price": (r.get("gen") or {}).get("price"), "gen_addr": str((r.get("gen") or {}).get("address") or "")[:60]})
    cdf = pd.DataFrame(cons)
    e3_summary = []
    for sid, g in cdf.groupby("id"):
        prices = [float(p) for p in g["gen_price"].dropna() if str(p).replace(".", "").isdigit()]
        p_cons = (max(prices) - min(prices)) / max(min(prices), 1) if prices else None
        e3_summary.append({"id": sid, "name": g["name"].iloc[0], "n": len(g), "price_acc": (g["price"] == "对").mean(), "addr_acc": (g["addr"] == "对").mean(),
                           "price_rel_spread": round(p_cons, 2) if p_cons is not None else None, "price_consistent": (p_cons is not None and p_cons <= 0.25)})
    # E4
    names = {s["name"]: s for s in stores}
    e4_rows = []
    for items in e4:
        for it in items:
            nm = str(it.get("name", ""))
            hit = next((s for n, s in names.items() if overlap2(nm, n)), None)
            e4_rows.append({"name": nm, "in_catalog": bool(hit), "addr_ok": (check_addr(str(it.get("address") or ""), hit, streets) == "对") if hit else None, "price": it.get("price")})
    e4df = pd.DataFrame(e4_rows)
    # 校验器
    vr = []
    for phase, rows_x in (("E1盲测", e1), ("E2有依据", e2)):
        for r in rows_x:
            v = verify_record(r, streets)
            vr.append({"phase": phase, "id": r["id"], **v})
    vdf = pd.DataFrame(vr)
    vdf.to_csv(config.OUTPUTS / "verify_eval.csv", index=False, encoding="utf-8")
    summary = {"E1": df[df.phase == "E1盲测"][["addr", "price", "dishes"]].apply(lambda c: c.value_counts().to_dict()).to_dict(),
               "E2": df[df.phase == "E2有依据"][["addr", "price", "dishes"]].apply(lambda c: c.value_counts().to_dict()).to_dict(),
               "E3": e3_summary, "E4": {"n": int(len(e4df)), "in_catalog": int(e4df["in_catalog"].sum()), "addr_ok": int(e4df["addr_ok"].fillna(False).sum())},
               "verify": {"E1_pass": float(vdf[vdf.phase == "E1盲测"]["pass"].mean()), "E2_pass": float(vdf[vdf.phase == "E2有依据"]["pass"].mean()),
                          "E1_street_known": float(vdf[vdf.phase == "E1盲测"]["addr_street_known"].mean()), "E1_price_range": float(vdf[vdf.phase == "E1盲测"]["price_range"].mean())}}
    (config.OUTPUTS / "halluc_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
