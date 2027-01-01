"""搜索引擎结果采集（低频、带缓存）：用 360 搜索的公开结果页做两件事——
(1) 发现候选门店（探店文章、攻略）；(2) 为每家店取回含“人均 / 地址 / 评分”的摘要作为核验证据。
每条结果保存：标题、来源站点、跳转后的真实链接、摘要原文、查询词、抓取时间。
不做任何人机验证绕过；被拦截就停。必应在本机返回无关结果，已弃用。
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path

import requests

from . import config

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
      "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", "Accept-Language": "zh-CN,zh;q=0.9"}
MIN_INTERVAL = {"so": 4.0, "link": 1.5, "page": 3.0}
_last_call: dict[str, float] = {}
BLOCKED: set[str] = set()


def _cache_path(engine: str, query: str) -> Path:
    return config.RAW / "search" / engine / (hashlib.md5(query.encode("utf-8")).hexdigest() + ".json")


def _clean(fragment: str) -> str:
    fragment = re.sub(r"<script.*?</script>|<style.*?</style>", " ", fragment, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def _throttle(kind: str) -> None:
    wait = MIN_INTERVAL[kind] - (time.time() - _last_call.get(kind, 0))
    if wait > 0:
        time.sleep(wait)
    _last_call[kind] = time.time()


def _blocked(html_text: str) -> bool:
    head = html_text[:30000]
    return bool(re.search(r"安全验证|验证码|captcha|人机验证", head, flags=re.I)) and "res-list" not in html_text


def search_so(query: str, page: int = 1, resolve: bool = True) -> list[dict]:
    """360 搜索一页结果。resolve=True 时解析每条结果的跳转链接，补上真实目标站点。"""
    if "so" in BLOCKED:
        return []
    path = _cache_path("so", f"{query}|p{page}")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["results"]
    _throttle("so")
    r = requests.get("https://www.so.com/s", params={"q": query, "pn": (page - 1) * 10 + 1}, headers=UA, timeout=30)
    if r.status_code != 200 or _blocked(r.text):
        BLOCKED.add("so")
        raise RuntimeError(f"360 搜索被拦截或异常（status {r.status_code}），已停止")
    results = []
    for block in re.findall(r'<li class="res-list[^"]*".*?</li>', r.text, flags=re.S):
        title_m = re.search(r"<h3.*?</h3>", block, flags=re.S)
        link_m = re.search(r'<h3.*?<a[^>]+href="([^"]+)"', block, flags=re.S)
        cite_m = re.search(r"<cite[^>]*>(.*?)</cite>", block, flags=re.S)
        title = _clean(title_m.group(0)) if title_m else ""
        text = _clean(block)
        snippet = text[len(title):].strip() if text.startswith(title) else text
        snippet = re.sub(r"\s*反馈\s*$", "", snippet)
        link = html.unescape(link_m.group(1)) if link_m else ""
        results.append({"title": title[:120], "site": _clean(cite_m.group(1)) if cite_m else "", "link": link, "target": "",
                        "snippet": snippet[:500], "query": query, "engine": "so", "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    if resolve:
        for res in results:
            if "so.com/link" in res["link"]:
                res["target"] = resolve_link(res["link"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"query": query, "page": page, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def resolve_link(link: str) -> str:
    """360 的跳转页是一段 JS，真实目标在 location.href 里。"""
    if "link" in BLOCKED:
        return ""
    _throttle("link")
    try:
        headers = {**UA, "Referer": "https://www.so.com/s?q=referer"}
        r = requests.get(link, headers=headers, timeout=25, allow_redirects=False)
        m = re.search(r"(?:location(?:\.href|\.replace)\s*[=(]\s*|url=)[\"']?(https?://[^\"'\s>]+)", r.text)
        return m.group(1) if m else ""
    except requests.RequestException:
        return ""


def fetch_page(url: str, max_chars: int = 20000) -> str:
    """整页抓取并转成文本（缓存到 data/raw/pages）。失败返回空串。"""
    path = config.RAW / "pages" / (hashlib.md5(url.encode("utf-8")).hexdigest() + ".txt")
    if path.exists():
        return path.read_text(encoding="utf-8")
    if "page" in BLOCKED:
        return ""
    _throttle("page")
    try:
        r = requests.get(url, headers=UA, timeout=30)
        if r.status_code != 200 or _blocked(r.text):
            return ""
        text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", r.text, flags=re.S)
        text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()[:max_chars]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text
    except requests.RequestException:
        return ""


PRICE_RE = re.compile(r"(?:人均消费|人均价格|人均)[^\d￥¥]{0,4}[￥¥]\s*(\d{1,3}(?:\.\d+)?)|人均[^\d]{0,4}(\d{1,3})\s*元|[￥¥]\s*(\d{1,3})\s*/\s*人|(\d{2,3})\s*元\s*/\s*人")
ADDR_RE = re.compile(r"地\s*址[^\u4e00-\u9fffA-Za-z0-9]{0,3}([\u4e00-\u9fffA-Za-z0-9（）()·\-—]{5,40}?)(?=[，。；;、\s]|$)")
RATING_RE = re.compile(r"评分[^\d]{0,3}(\d(?:\.\d)?)\s*分?")


def fields(result: dict) -> dict:
    """从一条搜索摘要里抽出人均、地址、评分（原文字段，供复核）。"""
    text = f"{result['title']} {result['snippet']}"
    prices = [a or b or c or d for a, b, c, d in PRICE_RE.findall(text)]
    return {"price": [float(x) for x in prices], "addr": ADDR_RE.findall(text), "rating": RATING_RE.findall(text)}
