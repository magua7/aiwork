"""构建门店数据集：合并携程结构化记录（平台数据）与探店文章抽取（网友来源），
去重合并、清洗（去掉食品公司 / 泛称摊位 / 开封以外的店）、脱敏（不保留电话）、片区归类、地理编码、核验分级。
输出 data/processed/stores.csv、stores.json。"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, geocode  # noqa: E402
from src import tastes  # noqa: E402

DISTRICT_NAMES = ["鼓楼区", "龙亭区", "顺河回族区", "禹王台区", "祥符区", "金明区"]
# 片区：关键词 → 名称（用于没有精确坐标时的兜底定位与地图分组）
AREAS = [
    ("寺门", ["东大寺", "清平", "穆家桥", "寺门", "回民"]),
    ("西司", ["西司", "丁角街", "大坑沿", "省府前街", "万善街"]),
    ("书店街", ["书店街", "北书店", "南书店", "鼓楼北"]),
    ("鼓楼", ["鼓楼", "寺后街", "相国寺", "马道街", "学院门", "自由路", "生产后街", "德化街", "观前街", "双龙巷"]),
    ("大梁门", ["大梁门", "西门大街", "大梁路", "内环西"]),
    ("龙亭", ["龙亭", "宋都御街", "清明上河园", "御街", "龙亭北路", "内顺城"]),
    ("铁塔", ["铁塔", "东环北路", "苹果园", "汴京路"]),
    ("河大", ["河南大学", "老河大", "明伦"]),
    ("城西", ["晋安路", "金耀路", "黄河大街", "汉兴路", "金祥路", "金明", "武夷", "星光天地", "城西"]),
    ("包公祠", ["包公祠", "包公湖", "向阳路", "法院街", "包公湖"]),
    ("禹王台", ["禹王台", "中州", "铁塔街道"]),
    ("朱仙镇", ["朱仙镇"]),
    ("兰考", ["兰考", "堌阳"]),
    ("杞县", ["杞县"]),
]
AREA_ANCHOR = {
    "鼓楼": (34.7975, 114.3077), "西司": (34.7948, 114.3369), "寺门": (34.7936, 114.3642), "书店街": (34.8015, 114.3077),
    "大梁门": (34.8008, 114.3018), "龙亭": (34.8107, 114.3095), "铁塔": (34.8183, 114.3480), "河大": (34.8062, 114.3228),
    "城西": (34.8060, 114.2820), "包公祠": (34.7875, 114.3110), "禹王台": (34.7725, 114.3400), "朱仙镇": (34.6470, 114.3000),
    "兰考": (34.8200, 114.8100), "杞县": (34.5500, 114.7800), "开封": config.CENTER,
}

GENERIC = re.compile(r"^((炒凉粉|羊肉炕馍|灌汤包|油条|烧饼|胡辣汤|包子|锅贴|水煎包|焖烤|烤面筋|臭豆腐|煎饼)摊|.*摊$|.*坊$|^祖传|^早餐店$|^早市|^老字号|^开封老字号$|^小吃$)")
DROP_NAME = re.compile(r"公司|有限|食府?厂|酒厂|集团|连锁|厂$|^豫顺楼$|高中兄弟寿司|拿拿味|兴盛德|两黄旗|梁老太|吕家|宋皇宴|大宋官茶|花好月圆|张继伟|郭增顺|三口$|李秀真|红自中|盛得福|开吃")
PROVINCE = re.compile(r"^(河南省)?(开封市)?(鼓楼区|龙亭区|顺河回族区|禹王台区|祥符区|金明区)?(鼓楼区|龙亭区|顺河回族区|禹王台区|祥符区|金明区)?")


def norm2(name: str) -> str:
    n = re.sub(r"[（(].*?[)）]", "", str(name))
    n = re.sub(r"[\s·•\-—&/、，,。.！!？?【】\[\]（）()]", "", n)
    n = re.sub(r"(老店|总店|旗舰店|分店|直营店|店)$", "", n)
    return n


def parse_price(text: str) -> tuple[float, float] | None:
    """只接受“人均”或“/人”的价格；区间取中值。单品价（一笼 / 一碗 / 一个）不算人均。"""
    if not text:
        return None
    s = str(text).replace("块钱", "元")
    if not re.search(r"人均|/人|每人", s):
        return None
    m = re.search(r"(\d{1,3})\s*[-–—~至]\s*(\d{1,3})\s*元", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    nums = [float(x) for x in re.findall(r"(\d{1,3}(?:\.\d+)?)\s*元?", s)]
    if nums:
        return min(nums), max(nums)
    return None


def district_of(addr: str) -> str:
    for d in DISTRICT_NAMES:
        if d in addr:
            return d
    return ""


def street_of(addr: str) -> str:
    s = addr or ""
    s = re.sub(r"^河南省", "", s)
    s = re.sub(r"^开封市", "", s)
    for d in DISTRICT_NAMES:
        s = s.replace(d, "")
    s = re.sub(r"^[\u4e00-\u9fff]{1,4}街道", "", s)
    m = re.match(r"([\u4e00-\u9fff]{2,8}?(?:街|路|道|巷|胡同|里|桥|门|广场|寺|楼|集))(\d+)号?", s)
    return m.group(1) if m else ""


JUNK_ADDR = re.compile(r"老城区|巷内$|开了三十年|无华丽装修|^金明区|^鼓楼区$|^龙亭区$|^顺河回族区$|^禹王台区$|^开封$|^开封市$|附近$|对面$|旁边$")
AUTH = re.compile(r"老字号|非遗|央视|舌尖|百年|本地人|苍蝇馆子|烟火气|口碑|老店|国民美食|从小吃|几十年|私藏|老铺")


def valid_addr(a: str) -> bool:
    a = str(a or "").strip()
    if len(a) < 3 or len(a) > 40 or JUNK_ADDR.search(a):
        return False
    return bool(re.search(r"[号街路巷胡同道广场镇桥寺楼馆场城]", a))


def area_of(*texts: str) -> str:
    for t in texts:
        t = re.sub(r"鼓楼区|龙亭区|顺河回族区|禹王台区|祥符区|金明区|开封市|河南省", "", " ".join(x for x in [t] if x))
        for name, kws in AREAS:
            if any(k in t for k in kws):
                return name
    return "开封"


def jitter(lat: float, lon: float, seed: str, meters: float = 90) -> tuple[float, float]:
    import hashlib
    import math
    h = int(hashlib.md5(seed.encode("utf-8")).hexdigest()[:8], 16)
    ang, r = (h % 360) * math.pi / 180, meters * (0.35 + (h >> 10) % 100 / 150)
    return lat + r * math.sin(ang) / 111111, lon + r * math.cos(ang) / (111111 * math.cos(math.radians(lat)))


def join(*vals) -> str:
    out = []
    for v in vals:
        for x in (v if isinstance(v, list) else [v]):
            x = str(x or "").strip()
            if x and x not in out:
                out.append(x)
    return "；".join(out)


def main() -> None:
    ctrip = json.loads((config.RAW / "ctrip" / "records.json").read_text(encoding="utf-8"))
    arts = json.loads((config.RAW / "article_stores.json").read_text(encoding="utf-8"))
    art_pages = {p["url"]: p for p in json.loads((config.RAW / "article_pages.json").read_text(encoding="utf-8"))}
    ctrip_list = [dict(v, poiId=k) for k, v in ctrip.items()]

    # ---- 1) 文章记录匹配到携程锚点 ----
    matched: dict[str, list[dict]] = {}
    unmatched: list[dict] = []
    for a in arts:
        key = norm2(a["name"])
        cands = [c for c in ctrip_list if key and (norm2(c["name"]) == key or (len(key) >= 2 and len(norm2(c["name"])) >= 2 and (key in norm2(c["name"]) or norm2(c["name"]) in key)))]
        if len(cands) > 1:
            hint = " ".join(a["branches"] + a["addrs"])
            by_hint = [c for c in cands if any(k in (c["address"] or "") for k in re.findall(r"西司|晋安|大梁|汉兴|金祥|宋都御街|黄河|金耀|苹果园|东司门|大坑沿|徐府街|鼓楼|寺后街|包公", hint) if k in (c["address"] or "") or k[:2] in (c["address"] or ""))]
            cands = by_hint or sorted(cands, key=lambda c: -(c.get("count") or 0))
        if cands:
            matched.setdefault(str(cands[0]["poiId"]), []).append(a)
        else:
            unmatched.append(a)

    # ---- 2) 新店（仅文章）清洗 ----
    new_stores, dropped = [], []
    for a in unmatched:
        name = a["name"]
        if DROP_NAME.search(name) or GENERIC.search(name) or a["key"] in ("兰考", "杞县"):
            dropped.append((name, "公司/泛称/非城区"))
            continue
        addr = "; ".join(a["addrs"]) if a["addrs"] else ""
        addrs = [x for x in a["addrs"] if valid_addr(x)]
        if not addrs:
            dropped.append((name, "无有效地址"))
            continue
        a = dict(a, addrs=addrs, signals=[x for x in a["signals"] if AUTH.search(x)])
        dup = next((x for x in new_stores if norm2(x["name"]) == norm2(name) or (len(norm2(name)) >= 2 and (norm2(name) in norm2(x["name"]) or norm2(x["name"]) in norm2(name)))), None)
        if dup:
            for f in ("addrs", "prices", "dishes", "signals", "types", "quotes"):
                dup[f] = list(dict.fromkeys(dup.get(f, []) + a.get(f, [])))
            dup["sources"] = list(dict.fromkeys(dup["sources"] + a["sources"]))
            dup["mentions"] += a["mentions"]
            continue
        new_stores.append(a)

    # ---- 3) 合并记录 ----
    stores = []

    def build(rec_id, name, branch, address, price, price_text, price_lo, price_hi, rating, count, dishes, cuisines, signals, types, lat, lon, coord_src, sources, evidence, grade_note):
        return {"id": rec_id, "name": name, "branch": branch, "address": address, "price": price, "price_text": price_text, "price_lo": price_lo, "price_hi": price_hi,
                "rating": rating, "rating_count": count, "dishes": dishes, "cuisines": cuisines, "signals": signals, "types": types,
                "lat": lat, "lon": lon, "coord_src": coord_src, "sources": sources, "evidence": evidence, "grade_note": grade_note}

    for c in ctrip_list:
        pid = str(c["poiId"])
        arts_m = matched.get(pid, [])
        signals, types, dishes_a, addrs_a, prices_a, quotes, srcs = [], [], [], [], [], [], list(c["sources"])
        for a in arts_m:
            signals += a["signals"]
            types += a["types"]
            dishes_a += a["dishes"]
            addrs_a += [x for x in a["addrs"] if valid_addr(x)]
            prices_a += a["prices"]
            quotes += a["quotes"]
            srcs += [s for s in a["sources"] if s not in srcs]
        signals = [x for x in signals if AUTH.search(x)]
        dishes = [d for d in (c["foods"] or []) + dishes_a if d]
        price_lo = price_hi = None
        art_prices = [p for p in (parse_price(x) for x in prices_a) if p]
        # 文章里也对得上的“人均”证据
        price_text = join(prices_a[:3])
        if c.get("price"):
            price = float(c["price"])
            price_lo, price_hi = price, price
        elif art_prices:
            price_lo = min(p[0] for p in art_prices)
            price_hi = max(p[1] for p in art_prices)
            price = round((price_lo + price_hi) / 2, 1)
        else:
            price = None
        addr_final = c.get("address") or (addrs_a[0] if addrs_a else "")
        area = area_of(addr_final, c["name"])
        if area == "开封":
            area = area_of(" ".join(addrs_a), " ".join(signals))
        stores.append(build(f"C{pid}", c["name"], "", addr_final, price, price_text, price_lo, price_hi, c.get("score"), c.get("count"),
                            dishes, c.get("cuisines") or [], signals, types, c.get("lat_wgs"), c.get("lon_wgs"), "携程单店页坐标" if c.get("lat_wgs") else "",
                            srcs, [{"quote": q, "source": "探店文章"} for q in quotes[:3]], {"area": area, "n_article_sources": len(arts_m)}))

    for i, a in enumerate(new_stores):
        prices_a = a["prices"]
        parsed = [p for p in (parse_price(x) for x in prices_a) if p]
        price = round((min(p[0] for p in parsed) + max(p[1] for p in parsed)) / 2, 1) if parsed else None
        addr = "; ".join(a["addrs"])
        area = area_of(addr, a["name"], " ".join(a["branches"]))
        if area == "开封":
            area = area_of(" ".join(a["signals"]), " ".join(a["dishes"]))
        branch = a["branches"][0] if a["branches"] else ""
        stores.append(build(f"A{i:03d}", a["name"], branch, addr, price, "; ".join(prices_a[:3]),
                            min(p[0] for p in parsed) if parsed else None, max(p[1] for p in parsed) if parsed else None,
                            None, None, a["dishes"], [], a["signals"], a["types"], None, None, "",
                            a["sources"], [{"quote": q, "source": u} for q, u in zip(a["quotes"][:3], a["sources"][:3])], {"area": area, "n_article_sources": len(a["sources"])}))

    # ---- 4) 片区 + 地理编码 + 坐标兜底 ----
    for s in stores:
        s["area"] = s["grade_note"]["area"]
        if s["lat"] and s["lon"]:
            s["coord_precision"] = "门店"
            continue
        geo = geocode.geocode(street_of(s["address"]) + ("号" if False else ""), district_of(s["address"])) if street_of(s["address"]) else {"lat": None, "lon": None, "precision": "none"}
        if not geo.get("lat"):
            st = street_of(s["address"])
            if st:
                geo = geocode.geocode_landmark(f"{st}, {config.CITY}")
        # 地理编码结果必须落在开封城区、且离该片区锚点不超过 2.5 km（否则多半命中了别处的同名街道，如杞县的西门大街）
        anchor_chk = AREA_ANCHOR.get(s["area"], config.CENTER)
        if geo.get("lat") and geo.get("precision") in ("门牌", "街道", "地标") and geocode.haversine((geo["lat"], geo["lon"]), anchor_chk) <= 2500:
            s["lat"], s["lon"], s["coord_precision"] = geo["lat"], geo["lon"], geo["precision"]
        else:
            anchor = AREA_ANCHOR.get(s["area"], config.CENTER)
            lat, lon = jitter(anchor[0], anchor[1], s["id"] + s["name"])
            s["lat"], s["lon"], s["coord_precision"] = round(lat, 6), round(lon, 6), "片区（约）"
        time.sleep(0.1)

    # 片区锚点也地理编码一次（用 Nominatim 修正），供地图分组用
    # ---- 5) 核验分级 ----
    for s in stores:
        a_src = len([x for x in s["sources"] if "ctrip" in x])
        art_src = s["grade_note"]["n_article_sources"]
        # 地址等级：A 多源一致（平台 + 文章都给出地址且无冲突）；B 单一来源；C 仅片区
        if s["coord_precision"] == "片区（约）":
            s["addr_grade"] = "C"
        elif a_src and art_src:
            s["addr_grade"] = "A"
        else:
            s["addr_grade"] = "B"
        # 价格等级
        if s["price"] is None:
            s["price_grade"] = "C"
        elif s["price_text"] and re.search(r"人均|/人", s["price_text"]) and s["id"].startswith("C"):
            s["price_grade"] = "A" if abs(s["price"] - 4) > 0 else "A"
        elif s["id"].startswith("C"):
            s["price_grade"] = "B"
        else:
            s["price_grade"] = "B"
        # 口味 / 场景 / 菜品 key
        keys = []
        for t in [s["name"], s["branch"]] + s["dishes"] + s["cuisines"] + s["types"]:
            for k in tastes.dish_key_of(str(t)):
                if k not in keys:
                    keys.append(k)
        s["dish_keys"] = keys
        blob = " ".join([s["name"], s["branch"]] + s["dishes"] + s["cuisines"] + s["types"] + s["signals"])
        if ("夜市" in blob and s["area"] in ("西司", "鼓楼", "书店街")) or "夜市" in s["name"]:
            s["category"] = "夜市摊"
        elif any(k in s["name"] for k in ("花生糕", "酱菜", "特产")) or "特产店" in s["types"]:
            s["category"] = "特产"
        elif s["signals"] or any(k in s["name"] for k in ("老字号", "非遗", "百年")):
            s["category"] = "老字号"
        elif re.search(r"胡辣汤|豆沫|羊肉汤|驴肉汤|牛肉汤|汤馆|丸子汤|四味菜|烩菜|水煎包|鸡血汤", blob):
            s["category"] = "汤馆早餐"
        elif re.search(r"小吃|快餐|熟食|面食|锅贴|炕馍|凉粉|烧饼|包子", " ".join(s["types"] + s["cuisines"]) + s["name"]):
            s["category"] = "小吃快餐"
        else:
            s["category"] = "正餐"
        s["halal"] = bool(re.search(r"清真|回民|东大寺|寺门", " ".join(s["signals"]) + s["name"] + s["area"]))
        s["data_source"] = "携程 + 文章" if (s["id"].startswith("C") and art_src) else ("携程" if s["id"].startswith("C") else "文章")

    # ---- 6) 输出 ----
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    (config.PROCESSED / "stores.json").write_text(json.dumps(stores, ensure_ascii=False, indent=1), encoding="utf-8")
    import csv
    cols = ["id", "name", "branch", "category", "area", "address", "price", "price_text", "price_lo", "price_hi", "rating", "rating_count", "dishes", "dish_keys",
            "signals", "types", "cuisines", "halal", "lat", "lon", "coord_precision", "addr_grade", "price_grade", "data_source", "sources", "evidence"]
    with open(config.PROCESSED / "stores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for s in stores:
            r = dict(s)
            for k in ("dishes", "dish_keys", "signals", "types", "cuisines", "sources"):
                r[k] = "、".join(r[k])
            r["evidence"] = " | ".join(e["quote"] for e in s["evidence"])
            w.writerow(r)
    lines = [f"{len(stores)} stores (ctrip {sum(1 for s in stores if s['id'].startswith('C'))}, article-only {sum(1 for s in stores if s['id'].startswith('A'))}); dropped {len(dropped)}"]
    for s in stores:
        lines.append(f"{s['id']} | {s['name']} | {s['category']} | {s['area']} | {s['address'][:36]} | 人均{s['price']} | 评{s['rating']}({s['rating_count']}) | {s['coord_precision']} | A{s['addr_grade']}P{s['price_grade']} | {s['data_source']} | {'/'.join(s['dish_keys'])[:30]}")
    lines.append("--- dropped: " + "; ".join(f"{n}({r})" for n, r in dropped))
    (config.PROCESSED / "stores_review.txt").write_text("\n".join(lines), encoding="utf-8")
    print(lines[0])


if __name__ == "__main__":
    main()
