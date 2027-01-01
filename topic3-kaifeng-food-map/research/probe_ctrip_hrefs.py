"""看携程页面里有没有指向单店页的链接（带 resourceId），以便从列表 / 单店页出发做广度优先扩展。"""
import re
import sys
import time
from collections import Counter

import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

s = requests.Session()
s.headers.update(sh.UA)
for name, url in [("list_p1", "https://you.ctrip.com/restaurantlist/kaifeng165/p1.html"),
                  ("detail_pc", "https://you.ctrip.com/food/kaifeng165/107296.html"),
                  ("detail_h5", "https://gs.ctrip.com/html5/you/foods/fooddetail/165/15155988.html"),
                  ("fooditem", "https://you.ctrip.com/fooditem/kaifeng165/7755973-p1.html")]:
    time.sleep(4)
    r = s.get(url, headers=sh.UA, timeout=60)
    hrefs = Counter(re.findall(r'href="([^"]*(?:food|foods)/[^"]*\d{5,}[^"]*)"', r.text))
    print(f"\n== {name}: bytes {len(r.text)}, distinct hrefs {len(hrefs)}")
    for h, c in list(hrefs.items())[:12]:
        print("  ", c, h[:120])
    # 任意带 kaifeng165 的链接
    links = Counter(re.findall(r'(/(?:[a-z]+/)?kaifeng165/[A-Za-z0-9\-_./]+)', r.text))
    print("  kaifeng165 links:", links.most_common(12))
