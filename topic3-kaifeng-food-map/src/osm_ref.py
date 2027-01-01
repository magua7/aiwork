"""OSM 参照数据：开封市范围内的道路名（街道词典，用于校验生成地址的街道是否真实存在）与景点 / 夜市地标（地图锚点）。"""
import json
import sys
import time

import requests

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

UA = {"User-Agent": "Hometown-Food-Map-CourseBot/1.0 (course project; GitHub magua7)"}
OUT = config.RAW / "osm"
OUT.mkdir(parents=True, exist_ok=True)
ENDPOINTS = ["https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter"]


def overpass(q: str) -> dict:
    last = None
    for url in ENDPOINTS:
        try:
            r = requests.post(url, data={"data": q}, headers=UA, timeout=180)
            if r.status_code == 200:
                return r.json()
            last = f"{url} {r.status_code}"
        except Exception as e:
            last = f"{url} {type(e).__name__}"
        time.sleep(2)
    raise RuntimeError(last)


def main() -> None:
    q = '[out:json][timeout:120];area(3603283913)->.a;(way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified|pedestrian|living_street|service)$"]["name"](area.a););out tags;'
    j = overpass(q)
    names = sorted({e["tags"]["name"] for e in j["elements"] if e.get("tags", {}).get("name")})
    (OUT / "streets.json").write_text(json.dumps(names, ensure_ascii=False, indent=0), encoding="utf-8")
    print("streets:", len(names))
    q2 = '[out:json][timeout:120];area(3603283913)->.a;(nwr["tourism"~"^(attraction|museum)$"](area.a);nwr["amenity"="marketplace"](area.a);nwr["highway"="pedestrian"](area.a););out center tags;'
    j2 = overpass(q2)
    pois = []
    for e in j2["elements"]:
        t = e.get("tags", {})
        name = t.get("name") or t.get("name:zh")
        lat = e.get("lat") or (e.get("center") or {}).get("lat")
        lon = e.get("lon") or (e.get("center") or {}).get("lon")
        if name and lat:
            pois.append({"name": name, "kind": t.get("tourism") or t.get("amenity") or t.get("highway"), "lat": lat, "lon": lon})
    (OUT / "anchors.json").write_text(json.dumps(pois, ensure_ascii=False, indent=1), encoding="utf-8")
    print("anchors:", len(pois))


if __name__ == "__main__":
    main()
