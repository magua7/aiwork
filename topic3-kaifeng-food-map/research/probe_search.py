"""测试本机能否直接查询搜索引擎（低频：每个引擎 2 次，间隔 5 秒），只看是否返回正常结果。"""
import re
import time

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", "Accept-Language": "zh-CN,zh;q=0.9"}
Q = "开封 邢家锅贴 地址 人均"


def probe(name, url, params=None):
    try:
        s = requests.Session()
        r = s.get(url, params=params, headers=UA, timeout=25, allow_redirects=True)
        html = r.text
        title = re.search(r"<title>(.*?)</title>", html, flags=re.S)
        hits = len(re.findall(r"人均", html))
        addr = len(re.findall(r"地址", html))
        captcha = bool(re.search(r"验证|verify|captcha|安全验证|机器", html[:20000], flags=re.I))
        print(f"{name}: status {r.status_code}, final url {r.url[:80]}, bytes {len(html)}, title={title.group(1).strip()[:50] if title else None!r}, '人均'x{hits}, '地址'x{addr}, captcha-ish={captcha}")
        return html
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:150]}")


h = probe("so.com", "https://www.so.com/s", {"q": Q})
time.sleep(5)
probe("baidu", "https://www.baidu.com/s", {"wd": Q})
time.sleep(5)
probe("bing", "https://cn.bing.com/search", {"q": Q})
time.sleep(5)
if h:
    # 看一眼 so.com 结果块里能否抽到 (标题, 摘要)
    items = re.findall(r'<li class="res-list"(.*?)</li>', h, flags=re.S)
    print("so.com res-list blocks:", len(items))
    for it in items[:5]:
        t = re.sub(r"<.*?>", "", re.search(r"<h3.*?</h3>", it, flags=re.S).group(0)) if re.search(r"<h3.*?</h3>", it, flags=re.S) else "?"
        m = re.search(r"人均[^<]{0,60}", re.sub(r"<.*?>", "", it))
        print("  -", t.strip()[:60], "|", m.group(0)[:80] if m else "")
