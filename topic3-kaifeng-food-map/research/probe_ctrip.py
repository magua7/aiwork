"""测试：从已缓存的 360 搜索结果里取携程单店链接，解析跳转并读取页面，看是否含人均 / 地址 / 坐标 / 特色菜。"""
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.search_harvest import UA  # noqa: E402

cache = sorted((config.RAW / "search" / "so").glob("*.json"))
links = []
for p in cache:
    for r in json.loads(p.read_text(encoding="utf-8"))["results"]:
        if "ctrip" in r["link"] or "ctrip" in r["site"] or "携程" in r["snippet"]:
            links.append((r["title"][:40], r["link"]))
print("ctrip links in cache:", len(links))

s = requests.Session()
s.headers.update(UA)
for title, link in links[:3]:
    try:
        time.sleep(3)
        r = s.get(link, timeout=30, allow_redirects=True)
        final = r.url
        html_text = r.text
        print(f"\n== {title}\n final: {final[:120]} | status {r.status_code} | bytes {len(html_text)}")
        t = re.search(r"<title>(.*?)</title>", html_text, flags=re.S)
        print(" title:", (t.group(1).strip()[:80] if t else None))
        for key in ["人均", "地址", "营业时间", "特色菜", "推荐菜", " telephone", "lat", "lng", "latitude", "poiName", "commentScore", "score"]:
            print(f"   {key!r}: {html_text.count(key)}", end="")
        print()
        for m in re.finditer(r".{0,40}人均.{0,60}", re.sub(r"<[^>]+>", " ", html_text)):
            print("   人均 ctx:", m.group(0).replace("\n", " ")[:120])
            break
        for m in re.finditer(r".{0,20}地址.{0,80}", re.sub(r"<[^>]+>", " ", html_text)):
            print("   地址 ctx:", m.group(0).replace("\n", " ")[:120])
            break
        for m in re.finditer(r'"(?:lat|latitude)"\s*:\s*"?(-?\d+\.\d+)"?.{0,60}"?(?:lon|lng|longitude)"\s*:\s*"?(-?\d+\.\d+)', html_text):
            print("   coord:", m.group(1), m.group(2))
            break
        Path(config.RAW / "pages" / "_probe_ctrip.html").write_text(html_text, encoding="utf-8")
    except Exception as e:
        print("ERR", type(e).__name__, str(e)[:150])
