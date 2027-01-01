"""检查携程美食页里内嵌的数据：有没有结构化的餐厅 JSON（名称、地址、人均、坐标）。"""
import json
import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

url = sys.argv[1] if len(sys.argv) > 1 else "https://you.ctrip.com/food/kaifeng165/107296.html"
r = requests.get(url, headers=sh.UA, timeout=40)
html_text = r.text
Path("data/raw/pages/_ctrip_food.html").write_text(html_text, encoding="utf-8")
print("bytes", len(html_text))
for key in ["poiName", "POIName", "poiId", "人均", "avgPrice", "averagePrice", "price", "address", "Address", "latitude", "longitude", "commentScore", "commentCount", "cuisine", "recommendDish", "specialDish", "dishes", "shopName", "name\":", "__INITIAL_STATE__", "__NEXT_DATA__", "window.__", "iports"]:
    print(f"{key}: {html_text.count(key)}")
# 找出所有形如 "<script ...>window.XXX = {" 的入口
for m in re.finditer(r"<script[^>]*>(window\.[A-Za-z_$]+\s*=\s*)", html_text):
    print("script var:", html_text[m.start():m.start() + 80].replace("\n", " "))
# 抽取 poiName 附近片段
for m in list(re.finditer(r"poiName", html_text))[:3]:
    print("ctx:", html_text[max(0, m.start() - 300): m.start() + 500].replace("\n", " ")[:800])
    print("-----")
