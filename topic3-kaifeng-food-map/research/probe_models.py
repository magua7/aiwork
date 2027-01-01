"""免费模型接口自检（都是免费模型，0 元）：GLM-Z1 结构化抽取、bge-m3 向量、bge-reranker 重排、Kolors 文生图。"""
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src import llm  # noqa: E402

c = llm.Client(temperature=0.2, max_tokens=1500)
print("=== chat (GLM-Z1) ===")
t = time.time()
r = c.chat([{"role": "user", "content": "从下面的文字里抽取店铺信息，只输出 JSON：{\"name\": 店名, \"addr\": 地址, \"price\": 人均价格数字或 null}。"
                                       "文字：赵家名吃烩菜馆 地址 位于河南省开封市顺河回族区清平南北街3号，靠近南土街、河道街；四味菜 15/20/30 一碗。"}])
print("ok", r["ok"], "| latency", r.get("latency_s"), "| finish", r.get("finish_reason"), "| tokens", r.get("prompt_tokens"), r.get("completion_tokens"))
print("content:", (r.get("content") or r.get("error"))[:300])
print("reasoning head:", (r.get("reasoning") or "")[:160].replace("\n", " "))
print("parsed:", llm.extract_json(r.get("content") or ""))

print("\n=== embed (bge-m3) ===")
v = c.embed(["想吃辣的、便宜的夜市小吃", "开封灌汤包 皮薄馅多 灌汤流油"])
import math
cos = sum(a * b for a, b in zip(v[0], v[1])) / (math.sqrt(sum(a * a for a in v[0])) * math.sqrt(sum(b * b for b in v[1])))
print("dim", len(v[0]), "| cos", round(cos, 3))

print("\n=== rerank (bge-reranker-v2-m3) ===")
res = c.rerank("怕辣、爱吃面食、预算 50 元以内", ["老王家灌汤包 人均 30 元 鲜美多汁", "重庆火锅 人均 120 元 特辣", "张记烩面 人均 25 元 羊汤浓郁", "蛋糕甜品店 人均 60 元"])
print([(x["index"], round(x["relevance_score"], 3)) for x in res])

print("\n=== image (Kolors) ===")
t = time.time()
img = c.image("中国水彩插画，开封古城鼓楼夜市，小吃摊灯笼，温暖色调，俯视构图，无文字", negative_prompt="文字, 水印, 低质量")
print("ok", img["ok"], "| latency", round(time.time() - t, 1), "| seed", img.get("seed"), "| images", img.get("images"), "| err", img.get("error"))
if img["ok"] and img["images"]:
    url = img["images"][0]["url"]
    data = requests.get(url, timeout=120).content
    out = config.ROOT / "research" / "_kolors_probe.png"
    out.write_bytes(data)
    print("image bytes", len(data), "->", out.name)
