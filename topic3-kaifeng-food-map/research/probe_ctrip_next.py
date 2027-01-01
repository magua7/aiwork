"""解析携程美食页的 __NEXT_DATA__，找出含 poiId 的对象并打印字段。"""
import json
import re
import sys
from pathlib import Path


def walk(obj, path, hits, pred):
    if isinstance(obj, dict):
        if pred(obj):
            hits.append((path, obj))
        for k, v in obj.items():
            walk(v, f"{path}.{k}", hits, pred)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:400]):
            walk(v, f"{path}[{i}]", hits, pred)


html_text = Path("data/raw/pages/_ctrip_food.html").read_text(encoding="utf-8")
m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html_text, flags=re.S)
data = json.loads(m.group(1))
print("top keys:", list(data.keys()), "| props keys:", list(data.get("props", {}).keys()))
hits = []
walk(data, "$", hits, lambda d: "poiId" in d)
print("objects with poiId:", len(hits))
seen = set()
for path, obj in hits:
    key = tuple(sorted(obj.keys()))
    if key in seen:
        continue
    seen.add(key)
    print("\npath:", path[:160])
    print("keys:", list(obj.keys())[:60])
    print("sample:", json.dumps({k: (v if not isinstance(v, (list, dict)) else f"<{type(v).__name__} {len(v)}>") for k, v in obj.items()}, ensure_ascii=False)[:900])
# 列表型容器：同一父路径下有多少个 poi
parents = {}
for path, obj in hits:
    p = re.sub(r"\[\d+\]", "[]", path)
    parents[p] = parents.get(p, 0) + 1
print("\ncontainers:", sorted(parents.items(), key=lambda x: -x[1])[:8])
