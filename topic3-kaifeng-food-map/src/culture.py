"""美食文化介绍：基于资料（维基摘要 / 在售门店）生成菜品与片区的人文介绍；并做“有依据 vs 盲写”的事实核查对照。
输出 data/outputs/culture.json 与 data/outputs/factcheck.json。"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, llm  # noqa: E402

OUT = config.OUTPUTS / "culture"
OUT.mkdir(parents=True, exist_ok=True)

AREAS = ["鼓楼", "西司", "寺门"]


def chat_cached(key: str, prompt: str, temperature: float = 0.3, max_tokens: int = 1200) -> str:
    path = OUT / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("content", "")
    rec = {"key": key, **llm.Client(temperature=temperature, max_tokens=max_tokens).chat([{"role": "user", "content": prompt}])}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec.get("content") or ""


DISH_PROMPT = """请为“{name}”写一段 80–120 字的美食文化介绍，面向来开封的游客。
只能使用下面给出的资料中的事实（年代、典故、做法、在售门店与价格）；资料没有的内容不要写，不要编造传说、奖项或价格。
输出：第一行是介绍正文；第二行以“依据：”开头列出你用到的资料要点（用分号隔开）。
资料：
{refs}"""

AREA_PROMPT = """请为开封的“{area}”片区写一段 100–130 字的饮食人文介绍。
只能使用下面给出的资料（地标、门店名、招牌、价格、标签）；不要写资料里没有的店、年代或典故。
输出：第一行介绍正文；第二行以“依据：”开头列出用到的资料要点。
资料：
{refs}"""

FACT_JUDGE = """下面是关于“{name}”的一段介绍，以及参考资料。
请把介绍拆成若干条事实陈述，逐条判断：有依据（参考资料支持）/ 无依据（资料没提）/ 矛盾（与资料冲突）。
只输出 JSON 数组：[{{"claim": "陈述", "label": "有依据|无依据|矛盾"}}]

参考资料：
{refs}

介绍：
{intro}"""


def main() -> None:
    data = json.loads((config.PROCESSED / "dataset.json").read_text(encoding="utf-8"))
    stores, dishes = data["stores"], data["dishes"]
    by_id = {s["id"]: s for s in stores}
    # ---------- 菜品介绍（有依据） ----------
    dish_out = {}
    fact_dishes = [d for d in dishes if d["wiki_found"] and d["mentions"]][:6]

    def dish_work(d):
        serving = [by_id[x] for x in d["serving"] if x in by_id]
        refs = []
        if d["wiki_extract"]:
            refs.append(f"维基百科「{d['wiki_title']}」摘要：{d['wiki_extract'][:420]}")
        if serving:
            refs.append("在售门店：" + "；".join(f"{s['name']}（人均 {s['price']:.0f} 元，招牌 {'、'.join(s['dishes'][:5])}）" if s.get("price") else f"{s['name']}" for s in serving[:8]))
        txt = chat_cached(f"dish_{d['key']}", DISH_PROMPT.format(name=d["name"], refs="\n".join(refs)))
        return d["key"], {"name": d["name"], "refs": refs, "text": txt, "wiki_url": d["wiki_url"], "license": d["wiki_license"], "image": d["image"]}

    with ThreadPoolExecutor(max_workers=5) as pool:
        for k, v in pool.map(dish_work, [d for d in dishes if d["wiki_found"] and d["mentions"]][:6]):
            dish_out[k] = v
    # ---------- 片区介绍 ----------
    area_out = {}
    for a in AREAS:
        ss = [s for s in stores if s["area"] == a]
        if not ss:
            continue
        refs = "片区在册门店：" + "；".join(f"{s['name']}（{s['category']}，招牌 {'、'.join(s['dishes'][:4])}{'，人均 ' + format(s['price'], '.0f') + ' 元' if s.get('price') else ''}{'，' + '、'.join(s['signals'][:2]) if s.get('signals') else ''}）" for s in ss)
        txt = chat_cached(f"area_{a}", AREA_PROMPT.format(area=a, refs=refs))
        area_out[a] = {"name": a, "refs": [refs], "text": txt, "stores": [s["id"] for s in ss]}
    # ---------- 事实核查：有依据 vs 盲写 ----------
    fact = []
    for d in fact_dishes[:1]:
        refs = "\n".join(dish_out.get(d["key"], {}).get("refs", [])) or d["wiki_extract"]
        blind = chat_cached(f"blind_{d['key']}", f"请为“{d['name']}”写一段 80–120 字的美食文化介绍，面向来开封的游客。只输出介绍正文。", temperature=0.7)
        grounded = dish_out.get(d["key"], {}).get("text", "").split("\n")[0]
        for mode, intro in (("盲写", blind), ("有依据", grounded)):
            judged = llm.extract_json(chat_cached(f"judge_{mode}_{d['key']}", FACT_JUDGE.format(name=d["name"], refs=refs, intro=intro), temperature=0.0, max_tokens=2000)) or []
            labels = [str(x.get("label", "")) for x in judged if isinstance(x, dict)]
            fact.append({"key": d["key"], "name": d["name"], "mode": mode, "intro": intro[:400], "n_claims": len(labels),
                         "supported": labels.count("有依据"), "unsupported": labels.count("无依据"), "contradict": labels.count("矛盾"), "claims": judged[:12]})
        print("factcheck", d["name"], flush=True)
    out = {"dishes": dish_out, "areas": area_out, "factcheck": fact}
    (config.OUTPUTS / "culture.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("culture items:", len(dish_out), "dishes,", len(area_out), "areas,", len(fact), "factcheck rows")


if __name__ == "__main__":
    main()
