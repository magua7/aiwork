"""可视化：一日路线（OSRM 步行）、folium 交互地图（figures/food_map.html）、静态海报（figures/fig_poster.png）、
Kolors 水彩插画（figures/kolors_*.jpg，标注 AI 生成）。
用法：python -m src.maps [--tiles] [--kolors]"""
from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.recommend import store_meals  # noqa: E402

FIG = config.FIGURES
FIG.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Hometown-Food-Map-CourseBot/1.0 (course project; GitHub magua7)"}
TILE_URLS = {"light": "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png", "nolabel": "https://{s}.basemaps.cartocdn.com/light_nolabels/{z}/{x}/{y}.png"}


# ---------------- 路线 ----------------
def osrm_route(points: list[tuple[float, float]], profile: str = "foot") -> dict:
    """points: [(lon, lat), ...] → 返回 OSRM 路线（geometry 为 [[lat, lon], ...]）。"""
    coord = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    url = f"https://router.project-osrm.org/route/v1/{profile}/{coord}?overview=full&geometries=geojson&steps=false"
    for _ in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=40)
            if r.status_code == 200:
                j = r.json()
                if j.get("code") == "Ok":
                    route = j["routes"][0]
                    return {"distance_m": route["distance"], "duration_s": route["duration"],
                            "geometry": [[lat, lon] for lon, lat in route["geometry"]["coordinates"]],
                            "legs": [{"distance_m": leg["distance"], "duration_s": leg["duration"]} for leg in route["legs"]]}
        except requests.RequestException:
            pass
        time.sleep(2)
    return {}


def build_day_route(data: dict) -> dict:
    """一日五站：从推荐结果（P03 游客 / P09 本地老饕 / P02 夜宵 的融合+反网红 top10）按槽位挑店。"""
    top = json.loads((config.OUTPUTS / "rec_top10.json").read_text(encoding="utf-8"))["top10"]
    by_id = {s["id"]: s for s in data["stores"]}
    pool = []
    for pid in ("P03", "P09", "P02", "P05"):
        pool += [(pid, x["id"]) for x in top.get(pid, [])]
    def ok(slot, s):
        meals, cat, area, keys = store_meals(s), s["category"], s["area"], s.get("dish_keys") or []
        if slot == "早餐":
            return cat == "汤馆早餐" or "早餐" in meals
        if slot in ("午餐", "晚餐"):
            return "正餐" in meals and cat in ("老字号", "正餐")
        if slot == "下午茶":
            return "甜品" in meals or any(k in ("xingrencha", "jingmitianjiu", "bingtanglishui", "hongshuni", "huashengao") for k in keys)
        if slot == "夜宵":
            return "夜宵" in meals and (cat == "夜市摊" or area in ("西司", "鼓楼", "书店街"))
        return False

    slots = ["早餐", "午餐", "下午茶", "晚餐", "夜宵"]
    chosen, used, used_dishes = [], set(), set()
    for slot in slots:
        pick = None
        for pid, sid in pool:
            s = by_id[sid]
            if sid in used or not ok(slot, s):
                continue
            if slot != "早餐" and (set(s.get("dish_keys") or []) & used_dishes):
                continue  # 一天里不重复同一道主打
            pick = (pid, sid)
            break
        if pick is None:
            for pid, sid in pool:
                s = by_id[sid]
                if sid in used:
                    continue
                pick = (pid, sid)
                break
        if pick is None:
            continue
        pid, sid = pick
        s = by_id[sid]
        chosen.append({"slot": slot, "id": sid, "name": s["name"], "area": s["area"], "price": s["price"], "lat": s["lat"], "lon": s["lon"], "from": pid})
        used.add(sid)
        used_dishes.update(s.get("dish_keys") or [])
    route = osrm_route([(c["lat"], c["lon"]) for c in chosen])
    for c, leg in zip(chosen[1:], route.get("legs", [])):
        c["leg_from_prev_m"] = round(leg["distance_m"])
        c["leg_from_prev_min"] = round(leg["duration_s"] / 60)
    return {"stops": chosen, "route": route}



def build_day_route_fixed(data: dict) -> dict:
    """作者选点的“示例一日五站”：寺门清真早点 → 鼓楼灌汤包 → 老城甜点 → 豫菜正餐 → 西司夜市。
    坐标与 OSRM 步行里程由程序计算；每一项都能在数据集里按 id 查到来源与核验等级。"""
    by_id = {s["id"]: s for s in data["stores"]}
    picks = [("早餐", "C31569657"), ("午餐", "A000"), ("下午茶", "A017"), ("晚餐", "C20824704"), ("夜宵", "C10561031")]
    if not all(sid in by_id for _, sid in picks):
        return build_day_route(data)
    chosen = []
    for slot, sid in picks:
        s = by_id[sid]
        chosen.append({"slot": slot, "id": sid, "name": s["name"], "area": s["area"], "price": s["price"], "lat": s["lat"], "lon": s["lon"], "from": "作者选点"})
    route = osrm_route([(c["lat"], c["lon"]) for c in chosen])
    for c, leg in zip(chosen[1:], route.get("legs", [])):
        c["leg_from_prev_m"] = round(leg["distance_m"])
        c["leg_from_prev_min"] = round(leg["duration_s"] / 60)
    return {"stops": chosen, "route": route}


# ---------------- 瓦片底图 ----------------
def _deg2tile(lat: float, lon: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def fetch_basemap(lat_min, lat_max, lon_min, lon_max, z=14, style="nolabel", cache=FIG / "_tiles"):
    """拼接瓦片为一张 PIL 图，返回 (image, to_px(lat, lon) -> (x, y))。"""
    from PIL import Image
    cache.mkdir(parents=True, exist_ok=True)
    x0, y0 = _deg2tile(lat_max, lon_min, z)
    x1, y1 = _deg2tile(lat_min, lon_max, z)
    cols, rows = x1 - x0 + 1, y1 - y0 + 1
    img = Image.new("RGB", (cols * 256, rows * 256), "white")
    for i in range(cols):
        for j in range(rows):
            p = cache / f"{style}_{z}_{x0 + i}_{y0 + j}.png"
            if not p.exists():
                s = "abcd"[int(time.time() * 10) % 4]
                url = TILE_URLS[style].format(s=s, z=z, x=x0 + i, y=y0 + j)
                try:
                    r = requests.get(url, headers=UA, timeout=25)
                    if r.status_code == 200:
                        p.write_bytes(r.content)
                except requests.RequestException:
                    pass
                time.sleep(0.15)
            if p.exists():
                try:
                    img.paste(Image.open(p).convert("RGB"), (i * 256, j * 256))
                except Exception:
                    pass

    def to_px(lat: float, lon: float) -> tuple[float, float]:
        n = 2 ** z
        fx = (lon + 180) / 360 * n
        fy = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
        return (fx - x0) * 256, (fy - y0) * 256

    return img, to_px


# ---------------- 静态海报 ----------------
def poster(data: dict, route: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    stores = data["stores"]
    lats = [s["lat"] for s in stores]
    lons = [s["lon"] for s in stores]
    lat_min, lat_max = min(lats) - 0.012, max(lats) + 0.012
    lon_min, lon_max = min(lons) - 0.012, max(lons) + 0.012
    img, to_px = fetch_basemap(lat_min, lat_max, lon_min, lon_max, z=14, style="light")
    fig, ax = plt.subplots(figsize=(14, 14 * img.height / img.width), dpi=220)
    ax.imshow(img, extent=[0, img.width, img.height, 0])
    colors = {"老字号": "#c0392b", "正餐": "#8e44ad", "汤馆早餐": "#2c7fb8", "小吃快餐": "#e67e22", "夜市摊": "#d35400", "特产": "#27ae60"}
    for s in stores:
        x, y = to_px(s["lat"], s["lon"])
        ax.scatter([x], [y], s=46, c=colors.get(s["category"], "#555"), edgecolors="white", linewidths=0.8, zorder=3)
    # 路线
    geom = route.get("route", {}).get("geometry") or []
    if geom:
        pts = [to_px(lat, lon) for lat, lon in geom]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#e74c3c", lw=2.2, alpha=0.85, zorder=4)
    for i, c in enumerate(route.get("stops", []), 1):
        x, y = to_px(c["lat"], c["lon"])
        ax.scatter([x], [y], s=240, c="#ffd400", edgecolors="#b03a2e", linewidths=1.6, zorder=5)
        ax.text(x, y, str(i), ha="center", va="center", fontsize=9, weight="bold", zorder=6)
        ax.annotate(f"{i} {c['name'][:10]}（{c['slot']}）", (x, y), xytext=(8, -12), textcoords="offset points", fontsize=8.5, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b03a2e", alpha=0.9), zorder=7)
    ax.set_xlim(0, img.width)
    ax.set_ylim(img.height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"开封美食地图：{len(stores)} 家在册门店与“一日五站”示例路线", fontsize=15, weight="bold", pad=10)
    handles = [plt.Line2D([], [], marker="o", ls="", markerfacecolor=c, markeredgecolor="white", markersize=8, label=k) for k, c in colors.items()]
    handles.append(plt.Line2D([], [], color="#e74c3c", lw=2.2, label="步行路线"))
    ax.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.92, ncol=2)
    ax.text(0.995, 0.006, "底图 © OpenStreetMap contributors, © CARTO　数据：携程 / 探店文章（截至 2027-01-01）　图中店名为在册门店简称", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.2, color="#444")
    fig.tight_layout()
    fig.savefig(FIG / "fig_poster.png", dpi=220)
    plt.close(fig)
    print("poster written")


# ---------------- 交互地图 ----------------
def folium_map(data: dict, route: dict) -> None:
    import folium
    from folium import plugins
    stores = data["stores"]
    m = folium.Map(location=list(config.CENTER), zoom_start=13, tiles=None, control_scale=True)
    folium.TileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png", attr="© OpenStreetMap contributors © CARTO", name="CARTO 浅色").add_to(m)
    folium.TileLayer("https://webrd02.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}", attr="© 高德", name="高德（GCJ-02，仅参考）").add_to(m)
    colors = {"老字号": "red", "正餐": "purple", "汤馆早餐": "blue", "小吃快餐": "orange", "夜市摊": "darkred", "特产": "green"}
    fg_all = folium.FeatureGroup(name="全部门店（58）", show=True)
    for s in stores:
        grade = f"地址 {s['addr_grade']} / 价格 {s['price_grade']}"
        html = (f"<b>{s['name']}</b> <span style='color:#666'>({s['category']}·{s['area']})</span><br>"
                f"人均：{('%.0f 元' % s['price']) if s.get('price') else '暂无（模型估计会标注）'}　评分：{s['rating'] if s.get('rating') else '—'}（{s['rating_count'] or 0}）<br>"
                f"招牌：{('、'.join(s['dishes'][:6]) or '—')}<br>标签：{('、'.join(s['signals'][:3]) or '—')}<br>地址：{s['address']}<br>"
                f"核验：{grade}；坐标：{s['coord_precision']}；来源：{('携程' if s['data_source'].startswith('携程') else '文章')}（{len(s['sources'])} 条链接）")
        folium.CircleMarker([s["lat"], s["lon"]], radius=6, color=colors.get(s["category"], "gray"), fill=True, fill_opacity=0.85, weight=1,
                            popup=folium.Popup(html, max_width=340), tooltip=f"{s['name']}（{s['category']}）").add_to(fg_all)
    fg_all.add_to(m)
    # 推荐（融合+反网红）top10：P03 游客 / P09 老饕
    top = json.loads((config.OUTPUTS / "rec_top10.json").read_text(encoding="utf-8"))["top10"]
    by_id = {s["id"]: s for s in stores}
    for pid, color, label in (("P03", "cadetblue", "推荐：P03 灌汤包朝圣"), ("P09", "darkgreen", "推荐：P09 本地老饕")):
        fg = folium.FeatureGroup(name=label, show=(pid == "P03"))
        for rank, x in enumerate(top.get(pid, [])[:10], 1):
            s = by_id[x["id"]]
            popup = folium.Popup(f"<b>#{rank} {s['name']}</b>（{s['category']}·{s['area']}）<br>人均 {('%.0f' % s['price']) if s.get('price') else '—'} 元｜评分 {s['rating'] or '—'}<br>招牌：{'、'.join(s['dishes'][:5])}<br>{x.get('reason', '')}", max_width=300)
            folium.Marker([s["lat"], s["lon"]], icon=folium.Icon(color=color, icon="cutlery", prefix="fa"), popup=popup, tooltip=f"#{rank} {s['name']}").add_to(fg)
        fg.add_to(m)
    # 路线
    fg_r = folium.FeatureGroup(name="一日五站（示例路线）", show=True)
    geom = route.get("route", {}).get("geometry") or []
    if geom:
        folium.PolyLine(geom, color="#e74c3c", weight=4, opacity=0.8, tooltip=f"步行 {route['route']['distance_m'] / 1000:.1f} km").add_to(fg_r)
    for i, c in enumerate(route.get("stops", []), 1):
        folium.Marker([c["lat"], c["lon"]], icon=folium.DivIcon(html=f"<div style='background:#ffd400;border:2px solid #b03a2e;border-radius:50%;width:22px;height:22px;text-align:center;font-weight:bold;font-size:12px;line-height:20px'>{i}</div>"),
                      popup=folium.Popup(f"<b>{i} {c['name']}</b>（{c['slot']}，{c['area']}）<br>人均 {c['price'] if c['price'] else '—'} 元", max_width=260), tooltip=f"{i} {c['name']}（{c['slot']}）").add_to(fg_r)
    fg_r.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    title_html = ('<div style="position:fixed;top:8px;left:50px;z-index:9999;background:rgba(255,255,255,.92);padding:6px 10px;border-radius:6px;font-size:14px">'
                  f'<b>开封美食地图</b>（{len(stores)} 家门店 · 一日五站路线）　<span style="font-size:11px;color:#666">点位来自携程 / 探店文章，坐标精度见弹窗；底图 © OSM contributors / CARTO</span></div>')
    m.get_root().html.add_child(folium.Element(title_html))
    m.save(str(FIG / "food_map.html"))
    print("folium written")


# ---------------- Kolors 插画 ----------------
KOLORS = [
    ("kolors_night_market", "中国水彩插画，河南开封鼓楼夜市，古城楼与红灯笼，小吃摊位暖黄灯光，人群热闹，夜色，构图饱满，无文字无水印", "文字, 水印, 招牌文字, 低质量, 变形"),
    ("kolors_breakfast", "中国水彩插画，开封老城清晨的羊肉汤馆，大锅热气腾腾的羊汤，锅盔烧饼，市井早餐摊，温暖晨光，无文字", "文字, 水印, 招牌文字, 低质量"),
    ("kolors_specialty", "中国水彩插画，开封传统特产：花生糕、桶子鸡、酱菜，老字号铺面木招牌，怀旧暖色，静物，无文字", "文字, 水印, 招牌文字, 低质量"),
]


def kolors() -> None:
    from PIL import Image
    client = llm_client()
    prov = []
    for name, prompt, neg in KOLORS:
        out = FIG / f"{name}.jpg"
        if out.exists():
            continue
        res = client.image(prompt, negative_prompt=neg)
        if not res.get("ok") or not res.get("images"):
            print(name, "failed:", res.get("error"))
            continue
        url = res["images"][0]["url"]
        data_b = requests.get(url, timeout=120).content
        im = Image.open(io.BytesIO(data_b)).convert("RGB")
        im = im.resize((768, int(im.height * 768 / im.width)))
        im.save(out, "JPEG", quality=86)
        prov.append({"name": name, "prompt": prompt, "negative": neg, "seed": res.get("seed"), "model": config.IMAGE_MODEL, "file": out.name, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "label": "AI 生成插画，非实景"})
        print("kolors", name, "ok", round(out.stat().st_size / 1024), "KB")
    (FIG / "kolors_provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8")


def llm_client():
    from src import llm
    return llm.Client()


def main() -> None:
    data = json.loads((config.PROCESSED / "dataset.json").read_text(encoding="utf-8"))
    route_path = config.OUTPUTS / "route.json"
    if ("--route" in sys.argv) or (not route_path.exists()):
        route = build_day_route_fixed(data)
        route_path.write_text(json.dumps(route, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        route = json.loads(route_path.read_text(encoding="utf-8"))
    print("route stops:", [(c["slot"], c["name"], c.get("leg_from_prev_m")) for c in route["stops"]], "| total m:", round(route.get("route", {}).get("distance_m", 0)))
    poster(data, route)
    folium_map(data, route)
    if "--kolors" in sys.argv or not any(FIG.glob("kolors_*.jpg")):
        kolors()


if __name__ == "__main__":
    main()
