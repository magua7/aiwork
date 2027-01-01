"""开封 OSM 数据探测（按区域 ID 直接查询）：餐饮点位数量、标签完整度、样例。"""
import json
import sys
import time
from collections import Counter

import requests

UA = {"User-Agent": "hometown-food-map-probe/0.1 (course project)"}
OVERPASS = ["https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter"]


def overpass(query, timeout=180):
    last = None
    for url in OVERPASS:
        try:
            r = requests.post(url, data={"data": query}, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"{url} {r.status_code} {r.text[:100]}"
        except Exception as e:
            last = f"{url} {type(e).__name__} {str(e)[:80]}"
        time.sleep(2)
    raise RuntimeError(last)


AMEN = "^(restaurant|fast_food|food_court|cafe|ice_cream|pub|bar)$"
KAIFENG = 3603283913  # relation 3283913 开封市
DISTRICTS = {"鼓楼区": 4568527, "龙亭区": 4568453, "顺河回族区": 4568528, "禹王台区": 4568529, "祥符区": 4568336}

print("=== admin relation tags ===")
j = overpass(f'[out:json][timeout:60];rel({KAIFENG - 3600000000});out tags;')
print(json.dumps(j["elements"][0]["tags"], ensure_ascii=False)[:500])

print("\n=== overpass: prefecture ===")
q = f'[out:json][timeout:120];area({KAIFENG})->.a;(nwr["amenity"~"{AMEN}"](area.a);nwr["shop"~"^(bakery|confectionery|pastry|deli|farm|spices|tea|alcohol|seafood|butcher|greengrocer)$"](area.a);nwr["tourism"="attraction"]["food"="yes"](area.a););out center tags;'
j = overpass(q)
json.dump(j, open("research/_kaifeng_probe.json", "w", encoding="utf-8"), ensure_ascii=False)
els = [e for e in j["elements"] if e.get("tags")]
food = [e for e in els if e["tags"].get("amenity") in ("restaurant", "fast_food", "food_court", "cafe", "ice_cream", "pub", "bar")]
print("all POIs:", len(els), "| food amenities:", len(food), "| shops:", sum(1 for e in els if e["tags"].get("shop")))
print("by amenity:", Counter(e["tags"].get("amenity") for e in food).most_common())
print("with cuisine:", sum(1 for e in food if e["tags"].get("cuisine")), "| with name:", sum(1 for e in food if e["tags"].get("name")),
      "| with addr:*:", sum(1 for e in food if any(k.startswith("addr:") for k in e["tags"])),
      "| with phone:", sum(1 for e in food if e["tags"].get("phone") or e["tags"].get("contact:phone")),
      "| with opening_hours:", sum(1 for e in food if e["tags"].get("opening_hours")))
print("cuisine values:", Counter(c.strip() for e in food for c in (e["tags"].get("cuisine") or "").split(";") if c.strip()).most_common(30))
print("tag keys:", Counter(k for e in food for k in e["tags"]).most_common(30))
print("shop values:", Counter(e["tags"].get("shop") for e in els if e["tags"].get("shop")).most_common())
print("sample food:")
for e in food[:25]:
    print("  ", e["type"], e["id"], json.dumps(e["tags"], ensure_ascii=False)[:220])

print("\n=== per urban district (food amenities) ===")
for name, rid in DISTRICTS.items():
    qq = f'[out:json][timeout:90];area({3600000000 + rid})->.a;(nwr["amenity"~"{AMEN}"](area.a););out count;'
    try:
        c = overpass(qq)["elements"][0]["tags"]
        print(name, {k: v for k, v in c.items() if k.endswith("n") or k.startswith("ways") or k.startswith("relations") or k.startswith("nodes")})
    except Exception as ex:
        print(name, "ERR", ex)
    time.sleep(1.5)

print("\n=== famous names present? ===")
names = [(e["tags"].get("name", ""), e["tags"].get("amenity")) for e in food]
for key in ["第一楼", "黄家", "邢家", "马豫兴", "桶子鸡", "夜市", "鼓楼", "西司", "书城", "淮医", "老蔡", "曹婆婆", "王马", "莫家", "酱"]:
    print(key, [n for n in names if key in n[0]][:8])
