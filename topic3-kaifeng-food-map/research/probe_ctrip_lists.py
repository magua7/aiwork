"""携程榜单：打印 fooditem 页里的 foodList（菜品清单与 id），并试探餐厅列表页的 URL 形式与分页。"""
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402


def next_data(url):
    time.sleep(4)
    try:
        r = requests.get(url, headers=sh.UA, timeout=60)
    except Exception as e:
        return None, f"ERR {type(e).__name__}"
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    return (json.loads(m.group(1)) if m else None), f"status {r.status_code}, bytes {len(r.text)}"


data, info = next_data("https://you.ctrip.com/fooditem/kaifeng165/7755973-p1.html")
st = data["props"]["pageProps"]["initialState"]
print("fooditem page:", info)
print("foodList type/len:", type(st.get("foodList")).__name__, len(st.get("foodList") or []))
fl = st.get("foodList") or []
print("foodList sample:", json.dumps(fl[:60], ensure_ascii=False)[:1500])
print("dishDetail keys:", list((st.get("dishDetail") or {}).keys()))
print("pageIndex/pageSize:", st.get("pageIndex"), st.get("pageSize"))

for url in ["https://you.ctrip.com/food/kaifeng165/p1.html", "https://you.ctrip.com/food/kaifeng165/s5-c0-d-p1.html",
            "https://you.ctrip.com/food/kaifeng165/s5-c0-d-p2.html", "https://you.ctrip.com/food/kaifeng165/s5-c0-d-p3.html",
            "https://you.ctrip.com/food/ename165/p1.html", "https://you.ctrip.com/restaurantlist/kaifeng165/p1.html"]:
    d, info = next_data(url)
    print("\n==", url, "|", info)
    if not d:
        continue
    pp = d.get("props", {}).get("pageProps", {})
    stt = pp.get("initialState") or pp
    print("  state keys:", list(stt.keys())[:40])
    for k, v in stt.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "poiId" in v[0]:
            print(f"  list {k}: {len(v)} restaurants")
            for o in v[:40]:
                print("     -", o.get("poiId"), o.get("name"), "|", o.get("address"), "| 人均", o.get("averagePrice"), "| 评分", o.get("commentScore"), "(", o.get("commentCount"), ")")
        if k in ("totalCount", "total", "totalPages", "pageIndex", "pageSize"):
            print("  ", k, "=", v)
