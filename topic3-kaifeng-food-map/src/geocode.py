"""地理编码：Nominatim（OpenStreetMap）按地址 / 街道 / 地标取坐标，带缓存，每秒最多 1 次请求。
精度分级：门牌（addr:street+号命中）/ 街道（命中街道或其附近）/ 地标（夜市、广场、寺）/ 市中心兜底。"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import requests

from . import config

CACHE = config.RAW / "geocode"
UA = {"User-Agent": "Hometown-Food-Map-CourseBot/1.0 (course project; GitHub magua7)"}
_last = 0.0


def _search(q: str) -> list[dict]:
    global _last
    path = CACHE / (hashlib.md5(q.encode("utf-8")).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    time.sleep(max(0.0, 1.1 - (time.time() - _last)))
    _last = time.time()
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", params={"q": q, "format": "jsonv2", "limit": 5, "accept-language": "zh-CN", "countrycodes": "cn"}, headers=UA, timeout=30)
        rows = [{"lat": float(x["lat"]), "lon": float(x["lon"]), "type": x.get("type"), "osm_type": x.get("osm_type"), "display": x.get("display_name", "")} for x in r.json()] if r.status_code == 200 else []
    except (requests.RequestException, ValueError):
        rows = []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 6371000
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def _in_city(rows: list[dict]) -> list[dict]:
    return [r for r in rows if config.CITY in r["display"]]


def geocode(address: str, area: str = "") -> dict:
    """address 形如“寺后街8号”“清平南北街3号”；area 是区名，用于消歧。返回 lat/lon/precision/note。"""
    address = re.sub(r"[（(].*?[)）]", "", address).strip()
    m = re.match(r"([\u4e00-\u9fff]+?(?:街|路|道|巷|胡同|里|桥|门|广场|寺|楼))(\d*)号?", address)
    street, number = (m.group(1), m.group(2)) if m else ("", "")
    # 1) 完整地址
    for q, precision in ([f"{address}, {area}, {config.CITY}" if area else f"{address}, {config.CITY}", "门牌"] if street else [],
                         [f"{street}, {area}, {config.CITY}" if area else f"{street}, {config.CITY}", "街道"] if street else [],
                         [f"{address}, {config.CITY}", "地址文本"]):
        rows = _in_city(_search(q))
        if rows:
            best = rows[0]
            if precision == "门牌" and number and not any(number in r["display"] for r in rows):
                precision = "街道"
            return {"lat": best["lat"], "lon": best["lon"], "precision": precision, "query": q, "display": best["display"][:80]}
    return {"lat": None, "lon": None, "precision": "none", "query": address, "display": ""}


def geocode_landmark(name: str) -> dict:
    rows = _in_city(_search(f"{name}, {config.CITY}"))
    if rows:
        return {"lat": rows[0]["lat"], "lon": rows[0]["lon"], "precision": "地标", "query": name, "display": rows[0]["display"][:80]}
    return {"lat": None, "lon": None, "precision": "none", "query": name, "display": ""}
