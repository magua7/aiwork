"""环境探测（不下载模型、不产生明显费用）：接口余额、免费模型（含视觉 / 文生图）、地图数据源可达性、本机依赖。
Key 只从本地 .env 读取，不打印；只输出余额数字，不输出账号信息。"""
import json
import re
import sys
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings()
ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
if not ENV_FILE.exists():
    ENV_FILE = Path(r"D:\aatmp\aaaa\人工智能2\.env")
KEY = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV_FILE.read_text(encoding="utf-8"), flags=re.M))["SILICONFLOW_API_KEY"].strip()
BASE = "https://api.siliconflow.cn/v1"
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}


def section(title):
    print(f"\n=== {title} ===")


section("siliconflow balance")
try:
    r = requests.get(f"{BASE}/user/info", headers=H, timeout=30)
    j = r.json()
    d = j.get("data") or {}
    print("status", r.status_code, "| balance", d.get("balance"), "| totalBalance", d.get("totalBalance"), "| status", d.get("status"))
except Exception as e:
    print("ERR", type(e).__name__, str(e)[:150])

section("siliconflow free models")
free = {}
for t, st in [("text", "chat"), ("text", "embedding"), ("multimodal", "image-to-text"), ("image", "text-to-image"), ("multimodal", "text-to-image"), ("text", "reranker"), ("multimodal", "video-to-text"), ("audio", "text-to-speech")]:
    try:
        r = requests.get(f"{BASE}/models", headers=H, params={"type": t, "sub_type": st}, timeout=40)
        j = r.json()
        rows = j.get("data") or []
        names = [(m["id"], m.get("pricing")) for m in rows]
        zero = [n for n, p in names if p and not p.get("input") and not p.get("output")]
        paid = [n for n, p in names if p and (p.get("input") or p.get("output"))]
        print(f"{t}/{st}: total {len(rows)}, free {len(zero)}, paid {len(paid)}")
        if zero:
            print("   free:", zero)
        if paid and st in ("image-to-text", "text-to-image"):
            print("   paid:", paid[:12])
        free[f"{t}/{st}"] = zero
    except Exception as e:
        print(f"{t}/{st}: ERR", type(e).__name__, str(e)[:150])

section("map data sources (small probe around Changsha Wuyi Square)")
LAT, LON = 28.2282, 112.9388
query = f'[out:json][timeout:25];(node["amenity"~"restaurant|fast_food|cafe|food_court"](around:600,{LAT},{LON});way["amenity"~"restaurant|fast_food|cafe|food_court"](around:600,{LAT},{LON}););out center tags 8;'
for name, url in [("overpass.de", "https://overpass-api.de/api/interpreter"), ("kumi", "https://overpass.kumi.systems/api/interpreter"), ("private.coffee", "https://overpass.private.coffee/api/interpreter"), ("osm.ch", "https://overpass.osm.ch/api/interpreter"), ("mail.ru", "https://maps.mail.ru/osm/tools/overpass/api/interpreter")]:
    try:
        r = requests.post(url, data={"data": query}, headers={"User-Agent": "hometown-food-map-probe/0.1"}, timeout=40)
        j = r.json() if r.status_code == 200 else {}
        els = j.get("elements", [])
        sample = [(e.get("tags", {}).get("name") or e.get("tags", {}).get("name:en") or "?") for e in els[:4]]
        print(f"{name}: status {r.status_code}, elements {len(els)}, sample {sample}, bytes {len(r.content)}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:120]}")

for name, url, params in [
    ("nominatim", "https://nominatim.openstreetmap.org/search", {"q": "长沙 五一广场", "format": "json", "limit": 2}),
    ("amap", "https://restapi.amap.com/v3/place/text", {"keywords": "火锅", "city": "长沙", "key": "invalid"}),
    ("tencent", "https://apis.map.qq.com/ws/place/v1/search", {"keyword": "火锅", "boundary": "region(长沙,0)", "key": "invalid"}),
    ("baidu", "https://api.map.baidu.com/place/v2/search", {"query": "火锅", "region": "长沙", "ak": "invalid", "output": "json"}),
    ("tianditu", "https://api.tianditu.gov.cn/v2/search", {"postStr": '{"keyWord":"火锅","level":12,"mapBound":"112.9,28.1,113.1,28.3","queryType":1,"start":0,"count":2}', "type": "query", "tk": "invalid"}),
    ("wikimedia", "https://commons.wikimedia.org/w/api.php", {"action": "query", "list": "search", "srsearch": "Stinky tofu Changsha", "srnamespace": 6, "format": "json", "srlimit": 3}),
    ("github_raw", "https://raw.githubusercontent.com/magua7/aiwork/main/README.md", {}),
]:
    try:
        r = requests.get(url, params=params, headers={"User-Agent": "hometown-food-map-probe/0.1"}, timeout=30)
        body = r.text[:160].replace("\n", " ")
        print(f"{name}: status {r.status_code}, bytes {len(r.content)} | {body}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:120]}")

section("local python deps")
import importlib
for mod in ["folium", "matplotlib", "networkx", "sklearn", "pandas", "requests", "PIL", "numpy", "ortools", "shapely", "geopandas", "openpyxl", "websockets", "playwright", "selenium", "img2pdf", "fitz"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod}: OK {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"{mod}: missing ({type(e).__name__})")
print("python", sys.version.split()[0])
