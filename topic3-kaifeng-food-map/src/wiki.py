"""维基百科（zh）与 Wikimedia Commons：为菜品 / 特产取回可核验的史实摘要与带许可信息的图片。
所有内容按 CC BY-SA 署名；拿不到的条目留空，不用模型内容顶替。结果缓存到 data/raw/wiki/。"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

from . import config

API = "https://zh.wikipedia.org/w/api.php"
COMMONS = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "Hometown-Food-Map-CourseBot/1.0 (course project; GitHub magua7)"}
CACHE = config.RAW / "wiki"
IMG_DIR = config.DATA / "images"


def _get(url: str, params: dict) -> dict:
    for attempt in range(5):
        try:
            r = requests.get(url, params={**params, "format": "json", "formatversion": 2, "utf8": 1}, headers=UA, timeout=40)
            if r.status_code == 200:
                j = r.json()
                if "error" not in j or "busy" in json.dumps(j.get("error", {})):
                    return j
        except (requests.RequestException, ValueError):
            pass  # zh.wikipedia 的连接时常被重置，退避后重试
        time.sleep(1.5 * (attempt + 1))
    return {}


def search(term: str, limit: int = 5) -> list[str]:
    path = CACHE / "search" / (re.sub(r"[^\w\u4e00-\u9fff]+", "_", term) + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    j = _get(API, {"action": "query", "list": "search", "srsearch": term, "srlimit": limit})
    titles = [h["title"] for h in (j.get("query") or {}).get("search", [])]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(titles, ensure_ascii=False), encoding="utf-8")
    return titles


def article(title: str, chars: int = 1500) -> dict:
    """条目的开头摘要、页面图片（含许可）。没有该条目时 found=False。"""
    path = CACHE / "article" / (re.sub(r"[^\w\u4e00-\u9fff]+", "_", title) + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    j = _get(API, {"action": "query", "prop": "extracts|pageimages|info", "inprop": "url", "titles": title, "explaintext": 1,
                   "exintro": 1, "exchars": chars, "piprop": "name|thumbnail", "pithumbsize": 800, "redirects": 1})
    page = ((j.get("query") or {}).get("pages") or [{}])[0]
    rec = {"title": title, "found": "missing" not in page, "canonical": page.get("title", title), "url": page.get("fullurl", ""),
           "extract": (page.get("extract") or "")[:chars], "image_file": page.get("pageimage") or "", "image_thumb": (page.get("thumbnail") or {}).get("source", "")}
    if rec["found"] and rec["image_file"]:
        k = _get(COMMONS, {"action": "query", "prop": "imageinfo", "iiprop": "url|extmetadata", "titles": "File:" + rec["image_file"]})
        info = (((k.get("query") or {}).get("pages") or [{}])[0].get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        rec.update({"license": (meta.get("LicenseShortName") or {}).get("value", ""), "artist": re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", ""))[:80],
                    "image_desc_url": info.get("descriptionurl", "")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def download_image(url: str, name: str, max_width: int = 800) -> str:
    """下载缩略图并转成 JPEG（控制体积）；返回相对 data/images 的文件名，失败返回空串。"""
    if not url:
        return ""
    out = IMG_DIR / (re.sub(r"[^\w\u4e00-\u9fff]+", "_", name) + ".jpg")
    if out.exists():
        return out.name
    try:
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        if im.width > max_width:
            im = im.resize((max_width, int(im.height * max_width / im.width)))
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        im.save(out, "JPEG", quality=82)
        return out.name
    except Exception:
        return ""
