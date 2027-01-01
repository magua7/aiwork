"""合成最终数据集：data/processed/dataset.json（stores + dishes + 统计）。
门店补充：口味向量（按招牌菜汇总）、检索文本、性价比与真实感先验分；菜品补充：维基资料、口味属性、在售门店。"""
from __future__ import annotations

import json
import sys
from collections import Counter

sys.path.insert(0, str(__file__.rsplit("\\", 1)[0].rsplit("/", 1)[0]))
from src import config  # noqa: E402
from src import tastes  # noqa: E402

AUTH_BONUS = {"老字号": 0.9, "非遗": 0.9, "央视": 0.8, "百年": 0.9, "本地人": 0.8, "从小吃": 0.8, "老店": 0.7, "几十年": 0.7, "苍蝇馆子": 0.7, "口碑": 0.6, "烟火气": 0.6, "私藏": 0.6, "舌尖": 0.9}
SCENIC = ("龙亭", "清明上河园", "宋都御街", "小宋城", "双龙巷")


def store_taste(s: dict) -> dict:
    keys = s.get("dish_keys") or []
    if not keys:
        return {}
    vec = {}
    for d in tastes.DIMS:
        vals = [tastes.DISH_TASTE[k].get(d, 0) for k in keys if k in tastes.DISH_TASTE]
        if vals:
            vec[d] = round(max(vals), 2)
    return vec


def store_doc(s: dict) -> str:
    t = store_taste(s)
    words = "、".join(f"{k}{v:g}" for k, v in sorted(t.items(), key=lambda x: -x[1])[:6] if v >= 1)
    return (f"{s['name']}{('（' + s['branch'] + '）') if s.get('branch') else ''}，{s['category']}，{s['area']}片区。"
            f"人均约{s['price']:.0f}元。" if s.get("price") else f"{s['name']}，{s['category']}，{s['area']}片区。") + \
           (f"招牌：{'、'.join(s['dishes'][:10])}。" if s.get("dishes") else "") + (f"口味：{words}。" if words else "") + \
           (f"标签：{'、'.join(s['signals'])}。" if s.get("signals") else "") + (f"地址：{s['address']}。" if s.get("address") else "") + \
           (f"简介：{s['intro']}" if s.get("intro") else "")


def main() -> None:
    stores = json.loads((config.PROCESSED / "stores.json").read_text(encoding="utf-8"))
    dw = json.loads((config.PROCESSED / "dishes_wiki.json").read_text(encoding="utf-8"))
    for s in stores:
        s["taste"] = store_taste(s)
        s["doc"] = store_doc(s)
        auth = max([AUTH_BONUS[k] for k in AUTH_BONUS if any(k in x for x in s["signals"] + [s["name"]])] or [0.5])
        s["authenticity"] = round(auth, 2)
        s["scenic"] = 0.3 if any(x in s["address"] + s["name"] + s["area"] for x in SCENIC) else 0.0
        s["value"] = round(s["authenticity"] / max(s["price"] or 40, 8) * 30, 2)  # 真实感 / 价格（归一前）
    # 人工核验（营业状态）：作者（开封本地人）逐店确认；标为“否”的店从在册门店中剔除，单独记录
    closed_ids = set()
    hv_path = config.PROCESSED / "human_verified.csv"
    if hv_path.exists():
        import pandas as pd
        hv = pd.read_csv(hv_path, dtype=str).fillna("")
        ans = dict(zip(hv["id"], hv["still_open"]))
        for s in stores:
            if ans.get(s["id"]) == "否":
                closed_ids.add(s["id"])
            elif ans.get(s["id"]) == "是":
                s["open_verified"] = True
                s["human_open"] = "是"
    closed = [s for s in stores if s["id"] in closed_ids]
    for s in closed:
        s["closed"] = True
        s["human_open"] = "否"
    stores = [s for s in stores if s["id"] not in closed_ids]
    # 菜品
    keys = {d["key"] for d in dw}
    dishes = []
    for d in dw:
        k = d["key"]
        serving = [s["id"] for s in stores if k in (s.get("dish_keys") or [])]
        prices = [s["price"] for s in stores if s["price"] and k in (s.get("dish_keys") or [])]
        w = d.get("wiki") or {}
        dishes.append({"key": k, "name": d["name"], "category": d["category"], "where": d["where"], "taste": tastes.DISH_TASTE.get(k, {}),
                       "meals": tastes.DISH_MEALS.get(k, []), "wiki_found": bool(w.get("found")), "wiki_title": w.get("canonical"), "wiki_extract": (w.get("extract") or "")[:1200],
                       "wiki_url": w.get("url", ""), "wiki_license": w.get("license", ""), "mentions": d.get("mentions", False), "image": d.get("image", ""),
                       "serving": serving, "price_median": round(sorted(prices)[len(prices) // 2], 0) if prices else None})
    out = {"stores": stores, "closed": closed, "dishes": dishes,
           "stats": {"n_stores": len(stores), "n_closed": len(closed), "n_open_verified": sum(1 for s in stores if s.get("open_verified")),
                     "n_dishes": len(dishes), "with_price": sum(1 for s in stores if s["price"]),
                     "with_rating": sum(1 for s in stores if s["rating"]), "ctrip": sum(1 for s in stores if s["data_source"].startswith("携程")),
                     "with_ctrip_coord": sum(1 for s in stores if s["coord_precision"] == "门店"),
                     "wiki_found": sum(1 for d in dishes if d["wiki_found"]), "cat": dict(Counter(s["category"] for s in stores)),
                     "area": dict(Counter(s["area"] for s in stores)), "addr_grade": dict(Counter(s["addr_grade"] for s in stores)),
                     "price_grade": dict(Counter(s["price_grade"] for s in stores))}}
    (config.PROCESSED / "dataset.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
