"""确认 restdetail 链接的形式（是否跳转、页面大小），以及 specialdishdetail / fooditem 翻页。"""
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

s = requests.Session()
s.headers.update(sh.UA)


def load(url):
    time.sleep(4)
    r = s.get(url, timeout=60, allow_redirects=True)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    return r, (json.loads(m.group(1)) if m else None)


for url in ["https://you.ctrip.com/restdetail/kaifeng165/20824704.html",
            "https://you.ctrip.com/fooditem/kaifeng165/7755973-p2.html",
            "https://you.ctrip.com/specialdishdetail/kaifeng165/7755960.html",
            "https://you.ctrip.com/specialdishdetail/kaifeng165/7755960-p2.html"]:
    r, d = load(url)
    print(f"\n== {url}\n final: {r.url[:90]} | status {r.status_code} | bytes {len(r.text)} | data {'yes' if d else 'no'}")
    if not d:
        continue
    st = d["props"]["pageProps"].get("initialState", {})
    print("  state keys:", list(st.keys())[:20])
    rd = st.get("restaurantDetail")
    if rd:
        print("  detail:", {k: rd.get(k) for k in ("name", "address", "averagePrice", "commentScore", "commentCount", "googleCoord")})
        print("  nearby:", [(x["poiId"], x["name"][:18]) for x in st.get("moreRestaurantList", [])])
    for key in ("restList", "dishDetailRest", "restaurants", "restaurantList"):
        if isinstance(st.get(key), list):
            print(f"  {key}: {len(st[key])} ->", [(x.get("poiId"), x.get("name", "")[:16], x.get("averagePrice")) for x in st[key][:10]])
    for key in ("pageIndex", "pageSize", "total", "totalPages"):
        if key in st:
            print("  ", key, "=", st[key])
    links = sorted(set(re.findall(r'/restdetail/kaifeng165/(\d+)\.html', r.text)))
    print("  restdetail links:", len(links), links[:10])
