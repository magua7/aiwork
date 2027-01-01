"""找携程餐厅列表页的翻页 / 筛选 URL 形式。"""
import json
import re
import sys
import time
from collections import Counter

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) if False else None
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402


def get(url):
    time.sleep(4)
    r = requests.get(url, headers=sh.UA, timeout=60)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    return r, (json.loads(m.group(1)) if m else None)


r, d = get("https://you.ctrip.com/restaurantlist/kaifeng165/p1.html")
st = d["props"]["pageProps"]["initialState"]
print("filterData:", json.dumps(st["filterData"], ensure_ascii=False)[:1500])
print("urlParam:", json.dumps(st["urlParam"], ensure_ascii=False)[:800])
# 页面里出现的链接形式
links = Counter(re.findall(r'restaurantlist/kaifeng165/[A-Za-z0-9\-_./]+', r.text))
print("links in html:", links.most_common(30))
links2 = Counter(re.findall(r'(?:href|to)=[\"\'](/[a-z]*/*kaifeng165/[A-Za-z0-9\-_./?=&]+)', r.text))
print("hrefs:", links2.most_common(20))
# JS bundle 里可能有路由拼接
for m in re.finditer(r'.{60}restaurantlist.{80}', r.text):
    s = m.group(0)
    if "kaifeng165" not in s:
        print("js ctx:", s.replace("\n", " ")[:160])
