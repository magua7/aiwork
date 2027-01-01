"""测试搜索采集与字段抽取：两条查询，各打印标题、来源、抽到的价格 / 地址 / 评分。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search_harvest as sh  # noqa: E402

for q in ["开封 邢家锅贴 地址 人均", "开封 第一楼 灌汤包 人均 地址"]:
    for engine in ("so", "bing"):
        try:
            rows = sh.search_so(q) if engine == "so" else sh.search_bing(q)
        except RuntimeError as e:
            print(engine, "STOPPED:", e)
            continue
        print(f"\n[{engine}] {q}: {len(rows)} results")
        for r in rows[:8]:
            f = sh.fields(r)
            print(f"  - {r['title'][:50]} | site={r['site'][:30]} | price={f['price']} addr={f['addr'][:2]} rating={f['rating'][:2]}")
            print(f"      {r['snippet'][:150]}")
