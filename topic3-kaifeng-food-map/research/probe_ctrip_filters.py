"""试探携程餐厅列表的筛选 / 分页 URL：看返回的餐厅集合是否变化、filter 是否生效。"""
import json
import re
import sys
import time

import requests

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

BASE = "https://you.ctrip.com/restaurantlist/kaifeng165/"
CANDS = ["c4921-p1.html", "l583-p1.html", "c4908-p1.html", "s5-c4921-p2.html", "c4921-l583-p1.html", "p2.html?cuisine=4921",
         "c4921-p2.html", "c25930-p1.html", "c25924-p1.html", "c4902-p1.html"]
seen = {}
for path in CANDS:
    time.sleep(4)
    try:
        r = requests.get(BASE + path, headers=sh.UA, timeout=60)
    except Exception as e:
        print(path, "ERR", type(e).__name__)
        continue
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    if not m:
        print(f"{path}: status {r.status_code}, no data")
        continue
    d = json.loads(m.group(1))
    st = d["props"]["pageProps"]["initialState"]
    lp = st.get("listPageData") or {}
    rests = lp.get("restaurants") or []
    ids = [x["poiId"] for x in rests]
    new = [i for i in ids if i not in seen]
    for x in rests:
        seen.setdefault(x["poiId"], x)
    filt = lp.get("filter") or {}
    active = {k: [c["name"] for c in v if c.get("checked") or c.get("selected") or c.get("isActive")] for k, v in filt.items() if isinstance(v, list)}
    router = st["urlParam"]["envObj"]["routerParams"]
    print(f"{path}: status {r.status_code}, total={lp.get('total')}, n={len(ids)}, new={len(new)}, router={router}, active={ {k: v for k, v in active.items() if v} }")
    print("   ", [(x["name"][:22], x.get("averagePrice")) for x in rests[:6]])
print("\nunique restaurants so far:", len(seen))
print("sample filter item keys:", json.dumps(st.get("filterData", {}).get("cuisine", [{}])[1], ensure_ascii=False)[:300])
