"""必应可用性复测：只用 q 参数（不带 ensearch / mkt），看 b_algo 块是否与查询相关，摘要是否含人均 / 地址。低频：3 次查询。"""
import html
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

s = requests.Session()
s.headers.update(sh.UA)
for q in ["开封 化三驴肉汤 地址 人均", "开封 白凤杰花生糕 地址", "开封 晋阳豫 糕点 地址"]:
    time.sleep(4)
    r = s.get("https://cn.bing.com/search", params={"q": q}, timeout=30)
    blocks = re.findall(r'<li class="b_algo".*?</li>', r.text, flags=re.S)
    print(f"\n{q}: status {r.status_code}, bytes {len(r.text)}, b_algo={len(blocks)}, title={re.search(r'<title>(.*?)</title>', r.text, flags=re.S).group(1).strip()[:40]!r}")
    for b in blocks[:6]:
        t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", b))).strip()
        print("  -", t[:170])
