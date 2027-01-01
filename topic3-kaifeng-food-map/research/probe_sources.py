"""其他来源探测：zh.wikipedia / wikidata 里的开封菜品与老字号、OSM 里的景点与夜市（作为地图底图与路线锚点）。"""
import json
import time

import requests

UA = {"User-Agent": "hometown-food-map-probe/0.1 (course project)"}


def wiki_search(lang, q, limit=5):
    r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", params={"action": "query", "list": "search", "srsearch": q, "srlimit": limit, "format": "json", "utf8": 1}, headers=UA, timeout=30)
    return [(h["title"], h.get("snippet", "")[:60]) for h in r.json().get("query", {}).get("search", [])]


print("=== zh.wikipedia reachability & search ===")
for q in ["开封 灌汤包", "开封 第一楼", "马豫兴 桶子鸡", "鲤鱼焙面", "开封 杏仁茶", "羊肉炕馍", "开封 花生糕", "鼓楼夜市 开封", "开封 锅贴 邢家", "开封菜", "套四宝", "黄焖鱼 开封", "炒凉粉 开封"]:
    try:
        print(q, "->", wiki_search("zh", q))
    except Exception as e:
        print(q, "ERR", type(e).__name__, str(e)[:120])
    time.sleep(0.6)

print("\n=== wikidata: restaurants in Kaifeng ===")
q = """SELECT ?item ?itemLabel ?addr ?coord WHERE {
  ?item wdt:P131+ wd:Q173907 .
  OPTIONAL { ?item wdt:P625 ?coord }
  OPTIONAL { ?item wdt:P969 ?addr }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
} LIMIT 60"""
try:
    r = requests.get("https://query.wikidata.org/sparql", params={"query": q, "format": "json"}, headers=UA, timeout=60)
    rows = [(b["itemLabel"]["value"], b.get("addr", {}).get("value"), b.get("coord", {}).get("value")) for b in r.json()["results"]["bindings"]]
    print(r.status_code, len(rows), rows[:30])
except Exception as e:
    print("ERR", type(e).__name__, str(e)[:200])

print("\n=== overpass: attractions / markets / food streets in Kaifeng (for map anchors) ===")
q = '[out:json][timeout:120];area(3603283913)->.a;(nwr["tourism"~"^(attraction|museum)$"](area.a);nwr["amenity"="marketplace"](area.a);nwr["highway"="pedestrian"](area.a);nwr["place"~"^(city|town|suburb|quarter|neighbourhood)$"](area.a););out center tags 300;'
for url in ["https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter"]:
    try:
        r = requests.post(url, data={"data": q}, headers=UA, timeout=150)
        els = r.json()["elements"]
        print(url.split("/")[2], "elements", len(els))
        for e in els:
            t = e.get("tags", {})
            if t.get("tourism") or t.get("amenity") or t.get("highway"):
                print("  ", e["type"], e["id"], t.get("name") or t.get("name:zh") or t.get("name:en"), "|", t.get("tourism") or t.get("amenity") or t.get("highway"), "|", t.get("name:en", ""))
        json.dump(r.json(), open("research/_kaifeng_anchors.json", "w", encoding="utf-8"), ensure_ascii=False)
        break
    except Exception as ex:
        print(url, "ERR", type(ex).__name__, str(ex)[:100])
