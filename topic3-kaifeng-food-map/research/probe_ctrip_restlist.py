"""解析携程餐厅列表页 restaurantlist/kaifeng165/pN.html 的结构：总数、分页、字段。"""
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402


def brief(v, depth=0):
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}:{brief(x, depth + 1)}" for k, x in list(v.items())[:25]) + "}" if depth < 3 else "{...}"
    if isinstance(v, list):
        return f"[{len(v)} x {brief(v[0], depth + 1) if v else '?'}]" if depth < 3 else f"[{len(v)}]"
    s = str(v)
    return s[:30] if not isinstance(v, (int, float)) else str(v)


for page in (1, 2):
    url = f"https://you.ctrip.com/restaurantlist/kaifeng165/p{page}.html"
    time.sleep(4)
    r = requests.get(url, headers=sh.UA, timeout=60)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    d = json.loads(m.group(1))
    st = d["props"]["pageProps"]["initialState"]
    print(f"\n== page {page}: status {r.status_code}, bytes {len(r.text)}")
    for k in ("urlParam", "districtEName"):
        print(" ", k, "=", st.get(k))
    for k in ("specialListData", "mustEatRestList", "filterData", "listPageData"):
        v = st.get(k)
        print(f"  {k}: {brief(v)}")
    lp = st.get("listPageData") or {}
    for kk, vv in lp.items():
        if not isinstance(vv, (list, dict)):
            print("    listPageData.", kk, "=", vv)
    for kk, vv in lp.items():
        if isinstance(vv, list) and vv and isinstance(vv[0], dict):
            print(f"    list {kk}: {len(vv)} items; keys={sorted(vv[0].keys())}")
            for o in vv[:8]:
                print("       -", o.get("poiId"), o.get("name"), "|", o.get("address"), "| 人均", o.get("averagePrice"), "| 评分", o.get("commentScore"), "(", o.get("commentCount"), ") |", (o.get("googleCoord") or o.get("gaodeCoord") or None))
