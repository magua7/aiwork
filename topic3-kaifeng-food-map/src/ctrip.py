"""携程开封美食数据的采集：只读取公开页面的服务端内嵌数据（__NEXT_DATA__），低频（≥5 秒一次），
遇到人机验证页立即停止，不做任何绕过。每条记录保留来源链接与抓取时间；电话、图片不入库（脱敏与版权考虑）。
可读的页面类型：
  restaurantlist/kaifeng165/p1.html       推荐榜单首页（15 家）
  fooditem/kaifeng165/<foodId>-p1.html    “某菜哪里吃”（约 9 家）
  food/kaifeng165/<resourceId>.html       单店页（含坐标 + 附近 6 家）
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests

from . import config

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", "Accept-Language": "zh-CN,zh;q=0.9"}
ORIGIN = "https://you.ctrip.com"
CACHE = config.RAW / "ctrip"
MIN_INTERVAL = 5.0
_last = 0.0
BLOCKED = False


def _clean_food(f) -> str:
    if isinstance(f, dict):
        return str(f.get("name") or f.get("foodName") or f.get("title") or "").strip()
    return str(f or "").strip()


def _brief(rec: dict) -> dict:
    g = rec.get("googleCoord") or {}
    a = rec.get("gaodeCoord") or {}
    return {"poiId": rec.get("poiId"), "name": rec.get("name"), "address": rec.get("address"), "price": rec.get("averagePrice"),
            "score": rec.get("commentScore"), "count": rec.get("commentCount"), "foods": [_clean_food(f) for f in (rec.get("foods") or []) if _clean_food(f)][:30],
            "cuisines": [c.get("name") if isinstance(c, dict) else c for c in (rec.get("cuisines") or [])],
            "intro": (rec.get("introduction") or "").strip()[:300],
            "lat_wgs": g.get("lat"), "lon_wgs": g.get("lon"), "lat_gcj": a.get("lat"), "lon_gcj": a.get("lon")}


def fetch(url: str) -> dict | None:
    """返回页面的 __NEXT_DATA__；被拦截时抛 RuntimeError。"""
    global _last, BLOCKED
    if BLOCKED:
        raise RuntimeError("携程已要求人机验证，已停止")
    time.sleep(max(0.0, MIN_INTERVAL - (time.time() - _last)))
    _last = time.time()
    r = requests.get(url, headers=UA, timeout=60, allow_redirects=True)
    if "verify.ctrip.com" in r.url:
        BLOCKED = True
        raise RuntimeError("携程跳转到人机验证页，已停止")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    if r.status_code != 200 or not m:
        return None
    return json.loads(m.group(1))


def state(url: str) -> dict:
    data = fetch(url)
    if not data:
        return {}
    return data.get("props", {}).get("pageProps", {}).get("initialState") or {}


class Store:
    """按 poiId 合并来自不同页面的记录，保留来源。"""

    def __init__(self) -> None:
        self.path = CACHE / "records.json"
        CACHE.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict] = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.pages: list[dict] = json.loads((CACHE / "pages.json").read_text(encoding="utf-8")) if (CACHE / "pages.json").exists() else []

    def add(self, rec: dict, url: str, via: str) -> None:
        key = str(rec.get("poiId"))
        if not key or not rec.get("name"):
            return
        cur = self.records.get(key) or {**_brief(rec), "sources": [], "via": []}
        new = _brief(rec)
        for k, v in new.items():
            if v not in (None, "", []) and cur.get(k) in (None, "", []):
                cur[k] = v
        cur["name"] = new["name"] or cur["name"]
        if url not in cur["sources"]:
            cur["sources"].append(url)
        if via not in cur["via"]:
            cur["via"].append(via)
        cur["fetched_at"] = time.strftime("%Y-%m-%d")
        self.records[key] = cur

    def save(self) -> None:
        self.path.write_text(json.dumps(self.records, ensure_ascii=False, indent=1), encoding="utf-8")
        (CACHE / "pages.json").write_text(json.dumps(self.pages, ensure_ascii=False, indent=1), encoding="utf-8")

    def done(self, url: str) -> bool:
        return any(p["url"] == url for p in self.pages)

    def mark(self, url: str, kind: str, n: int) -> None:
        self.pages = [p for p in self.pages if p["url"] != url] + [{"url": url, "kind": kind, "records": n, "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S")}]


def harvest_list(store: Store) -> list[int]:
    url = f"{ORIGIN}/restaurantlist/kaifeng165/p1.html"
    st = state(url)
    rests = (st.get("listPageData") or {}).get("restaurants") or []
    for r in rests:
        store.add(r, url, "推荐榜单首页")
    foods = (st.get("specialListData") or {}).get("destFoods") or []
    (CACHE / "dest_foods.json").write_text(json.dumps([{k: f.get(k) for k in ("foodId", "name", "introduction")} for f in foods], ensure_ascii=False, indent=1), encoding="utf-8")
    (CACHE / "filters.json").write_text(json.dumps(st.get("filterData"), ensure_ascii=False, indent=1), encoding="utf-8")
    store.mark(url, "list", len(rests))
    return [int(f["foodId"]) for f in foods if f.get("foodId")]


def harvest_fooditem(store: Store, food_id: int) -> int:
    url = f"{ORIGIN}/fooditem/kaifeng165/{food_id}-p1.html"
    st = state(url)
    recs = (st.get("restList") or []) + (st.get("dishDetailRest") or [])
    for r in recs:
        store.add(r, url, f"菜品页-{(st.get('dishDetail') or {}).get('name', food_id)}")
    store.mark(url, "fooditem", len(recs))
    return len(recs)


def harvest_detail(store: Store, resource_id: int) -> int:
    url = f"{ORIGIN}/food/kaifeng165/{resource_id}.html"
    st = state(url)
    rd = st.get("restaurantDetail") or {}
    if rd.get("name"):
        store.add(rd, url, "单店页")
    near = st.get("moreRestaurantList") or []
    for r in near:
        store.add(r, url, f"附近-{rd.get('name', resource_id)}")
    store.mark(url, "detail", 1 + len(near))
    return 1 + len(near)


def known_detail_ids() -> list[int]:
    """从搜索发现结果里收集单店页的 resourceId。"""
    ids: list[int] = []
    for name in ("discovery.json", "discovery2.json"):
        p = config.RAW / name
        if not p.exists():
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            for m in re.finditer(r"food/kaifeng165/(\d+)(?:-[\w]+)?\.html|fooddetail/165/(\d+)\.html|food/ename165/(\d+)/", (r.get("target") or "") + " " + (r.get("link") or "")):
                ids.append(int(next(g for g in m.groups() if g)))
    return sorted(set(ids))


def main() -> None:
    store = Store()
    try:
        food_ids = harvest_list(store) if not store.done(f"{ORIGIN}/restaurantlist/kaifeng165/p1.html") else []
        store.save()
        extra = [7778147]  # 杏仁茶（来自搜索发现）
        for fid in food_ids + extra:
            if not store.done(f"{ORIGIN}/fooditem/kaifeng165/{fid}-p1.html"):
                n = harvest_fooditem(store, fid)
                print(f"fooditem {fid}: {n} records", flush=True)
                store.save()
        for rid in known_detail_ids():
            if not store.done(f"{ORIGIN}/food/kaifeng165/{rid}.html"):
                n = harvest_detail(store, rid)
                print(f"detail {rid}: {n} records", flush=True)
                store.save()
    except RuntimeError as exc:
        print("STOPPED:", exc)
    store.save()
    print(f"records: {len(store.records)}, pages: {len(store.pages)}, with coords: {sum(1 for r in store.records.values() if r.get('lat_wgs'))}")


if __name__ == "__main__":
    main()
