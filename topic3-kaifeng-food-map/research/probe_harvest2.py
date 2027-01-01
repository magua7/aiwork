"""测试：(1) 带 Referer 能否解析 360 跳转链接；(2) site: 限定查询（大众点评 / 美团 / 携程）的摘要是否带人均与地址。"""
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

print("=== redirect with referer ===")
rows = sh.search_so("开封 赵家名吃 四味烩菜 人均 地址")
for r in rows[:6]:
    if "so.com/link" in r["link"]:
        h = dict(sh.UA)
        h["Referer"] = "https://www.so.com/s?q=test"
        try:
            resp = requests.get(r["link"], headers=h, timeout=30, allow_redirects=False)
            loc = resp.headers.get("Location", "")
            print(" status", resp.status_code, "| Location:", loc[:140] if loc else None, "| bytes", len(resp.text))
            if not loc:
                import re
                m = re.search(r"(?:location(?:\.href|\.replace)\s*[=(]\s*|url=)[\"']?(https?://[^\"'\s>]+)", resp.text)
                print("   js target:", m.group(1)[:140] if m else None)
        except Exception as e:
            print(" ERR", type(e).__name__, str(e)[:100])
        time.sleep(2)

print("\n=== site-limited queries ===")
for q in ["site:dianping.com 开封 鼓楼 锅贴", "site:dianping.com 开封 杏仁茶", "site:meituan.com 开封 炒凉粉", "开封 赵家名吃 四味烩菜 人均 地址"]:
    try:
        rows = sh.search_so(q)
    except RuntimeError as e:
        print("STOPPED", e)
        break
    print(f"\n{q}: {len(rows)} results")
    for r in rows[:7]:
        f = sh.fields(r)
        print(f"  - {r['title'][:44]} | {r['site'][:24]} | price={f['price']} addr={f['addr'][:2]} rating={f['rating'][:2]}")
        print(f"      {r['snippet'][:170]}")
