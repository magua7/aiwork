"""确认：(1) 列表里的 poiId 是否就是单店页 URL 里的 id；(2) 轻量 html5 单店页是否内嵌数据。"""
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

time.sleep(4)
r = s.get("https://you.ctrip.com/food/kaifeng165/20824704.html", timeout=60)
m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
d = json.loads(m.group(1))
rd = d["props"]["pageProps"]["initialState"]["restaurantDetail"]
print("detail for 20824704:", {k: rd.get(k) for k in ("poiId", "name", "address", "averagePrice", "commentScore", "commentCount", "cuisines", "googleCoord", "gaodeCoord")})
print("  foods:", rd.get("foods")[:12] if isinstance(rd.get("foods"), list) else rd.get("foods"))
print("  introduction:", (rd.get("introduction") or "")[:200])
more = d["props"]["pageProps"]["initialState"]["moreRestaurantList"]
print("  more:", [(x["poiId"], x["name"], x.get("distance")) for x in more])

time.sleep(4)
r2 = s.get("https://gs.ctrip.com/html5/you/foods/fooddetail/165/15155988.html", timeout=60)
print("\nhtml5 bytes:", len(r2.text))
for key in ["averagePrice", "googleCoord", "gaodeCoord", "restaurantDetail", "__NEXT_DATA__", "foods", "address", "cuisines", "window.__INITIAL", "bfdInfo", "poiInfo"]:
    print(f"  {key}: {r2.text.count(key)}")
mm = re.search(r".{0,80}address.{0,200}", r2.text)
print("  ctx:", mm.group(0).replace("\n", " ") if mm else None)
