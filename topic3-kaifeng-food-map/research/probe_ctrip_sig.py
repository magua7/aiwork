"""解码携程列表项的 signature，找出单店页 URL 用的 resourceId，并用一次请求验证。"""
import base64
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

SIG = "AAEAAQAFcG9paWS1u3BGxJX_mum0Ntfh398r8C0_e5LQi1dP3VWV24frzQ==-tripsign"  # 黄家老店(西司店), poiId 20824704
raw = base64.b64decode(SIG.replace("-tripsign", ""))
print("bytes:", raw.hex(" "))
print("ascii:", re.sub(rb"[^\x20-\x7e]", b".", raw).decode())

# 通用解析：头 6 字节后，重复 [tag 0x0a? key len key][value]；这里直接找所有 varint 并打印


def varints(b):
    out, i = [], 0
    while i < len(b):
        shift, val, start = 0, 0, i
        while i < len(b):
            c = b[i]
            val |= (c & 0x7F) << shift
            i += 1
            if not c & 0x80:
                break
            shift += 7
        out.append((start, val))
    return out


print("varints from offset 13:", varints(raw[13:])[:12])
cands = sorted({v for _, v in varints(raw[13:]) if 10 ** 5 < v < 10 ** 10}, reverse=True)
print("candidate ids:", cands)

s = requests.Session()
s.headers.update(sh.UA)
for cid in cands[:3]:
    time.sleep(4)
    r = s.get(f"https://you.ctrip.com/food/kaifeng165/{cid}.html", timeout=60)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, flags=re.S)
    if not m:
        print(cid, "no data")
        continue
    rd = json.loads(m.group(1))["props"]["pageProps"]["initialState"]["restaurantDetail"]
    print(cid, "->", rd.get("name"), rd.get("address"), rd.get("averagePrice"), rd.get("googleCoord"))
