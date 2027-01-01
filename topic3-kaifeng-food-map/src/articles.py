"""探店文章采集与结构化抽取：从搜索发现结果里挑出可直接读取的攻略 / 探店 / 新闻 / 政府页面，
整页抓取成文本（缓存），再用免费的 GLM-Z1 抽取文中提到的门店（只抄原文，不补充），保留来源链接与原文片段。"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, llm  # noqa: E402
from src import search_harvest as sh  # noqa: E402

GOOD_DOMAINS = ("sohu.com", "163.com", "news.qq.com", "thepaper.cn", "sina.com.cn", "sina.cn", "jianshu.com", "kaifeng.cncn.com", "kaifeng.gov.cn",
                "henan.gov.cn", "hnr.cn", "chinadaily.com.cn", "dahe.cn", "people.com.cn", "xinhuanet.com", "cnr.cn", "cctv.com", "hfutao.com")
MIN_CHARS = 500

PROMPT = """下面是一篇与“开封美食”有关的网页正文。请抽取文中**明确提到的具体门店 / 摊位 / 特产店**（不要菜品名，除非它是店名的一部分）。
要求：
1. name 规范店名；branch 分店或位置（没有留空）；addr 只填原文给出的地址或方位（没有留空字符串）。
2. price 只填原文的价格表述并照抄数字（如“人均56元”“15/20/30一碗”“¥55/人”），原文没有就留空，**不要凭印象补充**。
3. dishes 填原文提到的招牌菜 / 品类；type 从 老字号正餐 / 小吃店 / 夜市摊 / 特产店 / 早餐汤店 / 其他 中选。
4. local_signal：原文是否有“本地人常去 / 本地人推荐 / 苍蝇馆子 / 老店 / 非遗 / 老字号 / 央视报道 / 景区 / 游客 / 网红”这类说法，原文照抄关键词（≤12 字），没有留空。
5. quote：能支撑该店信息的一段原文（40 字内，原样照抄）。
6. 只输出 JSON 数组，元素形如 {{"name": "", "branch": "", "addr": "", "price": "", "dishes": [], "type": "", "local_signal": "", "quote": ""}}。文中没有门店就输出 []。

网页正文：
"""


def norm(name: str) -> str:
    return re.sub(r"[\s·•\-—（）()【】\[\]]", "", re.sub(r"(老店|总店|旗舰店|分店|店)$", "", name.split("(")[0]))


def article_urls() -> list[str]:
    urls: list[str] = []
    seen = set()
    for name in ("discovery.json", "discovery2.json"):
        p = config.RAW / name
        if not p.exists():
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            t = r.get("target") or ""
            d = urlparse(t).netloc.replace("www.", "")
            if t and d.endswith(GOOD_DOMAINS) and t not in seen and not re.search(r"/video/|haokan|v\.qq|bilibili", t):
                seen.add(t)
                urls.append(t)
    return urls


def main() -> None:
    urls = article_urls()
    print("candidate article urls:", len(urls))
    texts = {}
    for u in urls:
        t = sh.fetch_page(u)
        if len(t) >= MIN_CHARS and "开封" in t:
            texts[u] = t
        print(f"  {len(t):6d} chars | {u[:90]}", flush=True)
    jobs = [{"key": hashlib.md5(u.encode()).hexdigest()[:12], "request": {"messages": [{"role": "user", "content": PROMPT + t[:9000]}], "temperature": 0.2, "max_tokens": 6000}}
            for u, t in texts.items()]
    print("extracting from", len(jobs), "pages")
    out = llm.run_jobs(jobs, config.RAW / "llm", concurrency=6)
    merged: dict[str, dict] = defaultdict(lambda: {"mentions": 0, "branches": set(), "addrs": set(), "prices": set(), "dishes": set(), "types": set(), "signals": set(), "sources": [], "quotes": []})
    for u, rec in zip(texts, out):
        items = llm.extract_json(rec.get("content") or "")
        if not isinstance(items, list):
            print("  parse failed:", u[:60])
            continue
        for it in items:
            name = str(it.get("name") or "").strip()
            if len(norm(name)) < 2:
                continue
            m = merged[norm(name)]
            m["name"] = name
            m["mentions"] += 1
            if it.get("branch"):
                m["branches"].add(str(it["branch"])[:40])
            if it.get("addr"):
                m["addrs"].add(str(it["addr"])[:60])
            if it.get("price"):
                m["prices"].add(str(it["price"])[:40])
            for d in it.get("dishes") or []:
                m["dishes"].add(str(d)[:20])
            if it.get("type"):
                m["types"].add(str(it["type"]))
            if it.get("local_signal"):
                m["signals"].add(str(it["local_signal"])[:20])
            if u not in m["sources"]:
                m["sources"].append(u)
            if it.get("quote"):
                m["quotes"].append(str(it["quote"])[:80])
    result = [{"key": k, "name": m["name"], "mentions": m["mentions"], "branches": sorted(m["branches"]), "addrs": sorted(m["addrs"]), "prices": sorted(m["prices"]),
               "dishes": sorted(m["dishes"]), "types": sorted(m["types"]), "signals": sorted(m["signals"]), "sources": m["sources"], "quotes": m["quotes"][:4]}
              for k, m in merged.items()]
    result.sort(key=lambda x: (-x["mentions"], x["name"]))
    (config.RAW / "article_stores.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (config.RAW / "article_pages.json").write_text(json.dumps([{"url": u, "chars": len(t)} for u, t in texts.items()], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pages read: {len(texts)}, unique stores from articles: {len(result)}")


if __name__ == "__main__":
    main()
