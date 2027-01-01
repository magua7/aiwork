"""通用：抓取携程页面并解析 __NEXT_DATA__，找出餐厅对象（含 poiId / address / averagePrice）。
用法：python research/probe_ctrip_list.py <url> [<url> ...]"""
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402


def walk(obj, path, hits):
    if isinstance(obj, dict):
        if "poiId" in obj and "address" in obj:
            hits.append((path, obj))
        for k, v in obj.items():
            walk(v, f"{path}.{k}", hits)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:600]):
            walk(v, f"{path}[{i}]", hits)


for url in sys.argv[1:]:
    time.sleep(4)
    try:
        r = requests.get(url, headers=sh.UA, timeout=60)
    except Exception as e:
        print(url, "ERR", type(e).__name__)
        continue
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    print(f"\n== {url}\n status {r.status_code}, bytes {len(r.text)}, next_data={'yes' if m else 'no'}")
    if not m:
        continue
    data = json.loads(m.group(1))
    hits = []
    walk(data, "$", hits)
    parents = {}
    for path, obj in hits:
        p = re.sub(r"\[\d+\]", "[]", path)
        parents.setdefault(p, []).append(obj)
    for p, objs in sorted(parents.items(), key=lambda x: -len(x[1])):
        keys = sorted({k for o in objs[:5] for k in o})
        print(f"  {p[:90]}: {len(objs)} objects; keys={keys[:30]}")
    # 打印最多 12 条 (name, address, averagePrice, score, coord)
    for p, objs in sorted(parents.items(), key=lambda x: -len(x[1]))[:1]:
        for o in objs[:12]:
            g = o.get("googleCoord") or {}
            print("    -", o.get("poiId"), o.get("name"), "|", o.get("address"), "| 人均", o.get("averagePrice"), "| 评分", o.get("commentScore"), "(", o.get("commentCount"), ") |", (g.get("latitude"), g.get("longitude")) if g else None, "| foods", (len(o["foods"]) if isinstance(o.get("foods"), list) else o.get("foods")))
    # 分页 / 总数线索
    st = data.get("props", {}).get("pageProps", {})
    for k in ("initialState", "pageData", "listData"):
        if k in st:
            v = st[k]
            if isinstance(v, dict):
                print("  state keys:", [kk for kk in v.keys()][:40])
                for kk in ("totalCount", "total", "totalPages", "currentPage", "pageSize"):
                    if kk in v:
                        print("   ", kk, "=", v[kk])
