"""可视化依赖探测：地图瓦片（OSM / Carto / 高德 / 腾讯）、步行路线（OSRM）、 Wikimedia 图片与许可。只取几张 256px 小图，不占空间。"""
import requests

UA = {"User-Agent": "hometown-food-map-probe/0.1 (course project)"}
Z, X, Y = 12, 3370, 1720  # 长沙市区附近的一块瓦片
tiles = [
    ("osm", f"https://tile.openstreetmap.org/{Z}/{X}/{Y}.png"),
    ("carto_light", f"https://a.basemaps.cartocdn.com/light_all/{Z}/{X}/{Y}.png"),
    ("carto_nolabel", f"https://a.basemaps.cartocdn.com/light_nolabels/{Z}/{X}/{Y}.png"),
    ("carto_dark", f"https://a.basemaps.cartocdn.com/dark_all/{Z}/{X}/{Y}.png"),
    ("amap_vec", f"https://webrd02.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={X}&y={Y}&z={Z}"),
    ("amap_sat", f"https://webst02.is.autonavi.com/appmaptile?style=6&x={X}&y={Y}&z={Z}"),
    ("tencent_vec", f"https://rt0.map.gtimg.com/tile?z={Z}&x={X}&y={Y}&style=8&scene=0"),
]
print("=== tiles ===")
for name, url in tiles:
    try:
        r = requests.get(url, headers=UA, timeout=25)
        ctype = r.headers.get("Content-Type", "")
        print(f"{name}: status {r.status_code}, {ctype}, {len(r.content)} bytes")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:120]}")

print("\n=== routing ===")
for name, url in [
    ("osrm_foot", "https://router.project-osrm.org/route/v1/foot/112.9388,28.2282;112.9700,28.2100?overview=false&steps=false"),
    ("osrm_car", "https://router.project-osrm.org/route/v1/driving/112.9388,28.2282;112.9700,28.2100?overview=false"),
    ("osrm_bike", "https://router.project-osrm.org/route/v1/bike/112.9388,28.2282;112.9700,28.2100?overview=false"),
]:
    try:
        r = requests.get(url, headers=UA, timeout=25)
        j = r.json() if r.status_code == 200 else {}
        legs = (j.get("routes") or [{}])[0]
        print(f"{name}: status {r.status_code}, code {j.get('code')}, distance {legs.get('distance')}, duration {legs.get('duration')}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:120]}")

print("\n=== wikimedia commons (image + license) ===")
S = "https://commons.wikimedia.org/w/api.php"
for q in ["Stinky tofu", "Changsha stinky tofu", "糖油粑粑", "Duo jiao yu tou"]:
    try:
        r = requests.get(S, headers=UA, params={"action": "query", "generator": "search", "gsrsearch": f"filetype:bitmap {q}", "gsrnamespace": 6, "gsrlimit": 3, "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": 640, "format": "json"}, timeout=30)
        j = r.json()
        pages = (j.get("query") or {}).get("pages") or {}
        rows = []
        for p in pages.values():
            ii = (p.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata") or {}
            rows.append((p.get("title", "")[:60], ii.get("width"), ii.get("height"), (meta.get("LicenseShortName") or {}).get("value")))
        print(q, "->", rows if rows else j.get("error"))
    except Exception as e:
        print(q, "ERR", type(e).__name__, str(e)[:120])

print("\n=== playwright browsers ===")
import asyncio
from playwright.async_api import async_playwright

async def main():
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch()
            pg = await b.new_page()
            await pg.set_content("<html><body style='font:40px sans-serif'>中文测试 OK</body></html>")
            await pg.screenshot(path="research/_pw_probe.png")
            await b.close()
        print("chromium: OK (screenshot written)")
    except Exception as e:
        print("chromium: unavailable ->", type(e).__name__, str(e)[:200])

asyncio.run(main())
