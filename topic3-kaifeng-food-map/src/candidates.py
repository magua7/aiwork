"""从“候选发现”的搜索摘要里抽取门店 / 摊位名称（用免费的 GLM-Z1 做信息抽取），合并去重后写入 data/raw/candidates.json。
模型只负责“从原文里抄出店名和原文中的地址 / 价格”，不补全、不推测；之后每家店再单独做核验查询。"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, llm  # noqa: E402

PROMPT = """下面是与“开封美食”有关的若干条搜索结果（标题 + 摘要 + 来源站点）。
请抽取其中**明确提到的具体门店或摊位名称**（老字号餐馆、小吃店、夜市摊位、特产店、早餐汤店等）。
要求：
1. 只抄原文出现的店名，不要菜品名（除非它本身就是店名的一部分，如“张杰杏仁茶”“邢家锅贴老店”）。
2. name 写规范店名（去掉“攻略”“怎么样”等网页标题噪声）；branch 写分店或位置描述（没有就留空）。
3. addr / price 只填原文出现的内容（价格照抄数字，如“人均56元”“15/20/30一碗”“¥55/人”），原文没有就留空字符串，**不要凭印象补充**。
4. dishes 填原文提到的招牌菜或品类；type 从 老字号正餐 / 小吃店 / 夜市摊 / 特产店 / 早餐汤店 / 其他 中选一个。
5. 只输出 JSON 数组，每个元素形如 {{"name": "", "branch": "", "addr": "", "price": "", "dishes": [], "type": "", "quote": "原文片段(40字内)"}}。

搜索结果：
"""


def norm(name: str) -> str:
    return re.sub(r"[\s·••\-—（）()【】\[\]]", "", re.sub(r"(老店|总店|旗舰店|分店|店)$", "", name.split("(")[0]))


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "discovery.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "candidates.json"
    tag = sys.argv[3] if len(sys.argv) > 3 else "candidates"
    rows = json.loads((config.RAW / src).read_text(encoding="utf-8"))
    chunks = [rows[i:i + 35] for i in range(0, len(rows), 35)]
    jobs = []
    for i, chunk in enumerate(chunks):
        text = "\n".join(f"[{j}] {r['title']} | {r['snippet'][:300]} | {r['target'] or r['site']}" for j, r in enumerate(chunk))
        jobs.append({"key": f"{tag}_{i:02d}", "request": {"messages": [{"role": "user", "content": PROMPT + text}], "temperature": 0.2, "max_tokens": 6000}})
    out = llm.run_jobs(jobs, config.RAW / "llm", concurrency=4)
    merged: dict[str, dict] = defaultdict(lambda: {"mentions": 0, "branches": set(), "addrs": set(), "prices": set(), "dishes": set(), "types": set(), "quotes": []})
    total = 0
    for rec in out:
        items = llm.extract_json(rec.get("content") or "")
        if not isinstance(items, list):
            print("parse failed:", rec["key"], (rec.get("content") or "")[:80])
            continue
        for it in items:
            name = str(it.get("name") or "").strip()
            if len(norm(name)) < 2:
                continue
            key = norm(name)
            total += 1
            m = merged[key]
            m["name"] = name
            m["mentions"] += 1
            for field, store in (("branch", "branches"), ("addr", "addrs"), ("price", "prices")):
                if it.get(field):
                    m[store].add(str(it[field])[:60])
            for d in it.get("dishes") or []:
                m["dishes"].add(str(d)[:20])
            if it.get("type"):
                m["types"].add(str(it["type"]))
            if it.get("quote"):
                m["quotes"].append(str(it["quote"])[:60])
    result = []
    for key, m in merged.items():
        result.append({"key": key, "name": m["name"], "mentions": m["mentions"], "branches": sorted(m["branches"]), "addrs": sorted(m["addrs"]),
                       "prices": sorted(m["prices"]), "dishes": sorted(m["dishes"]), "types": sorted(m["types"]), "quotes": m["quotes"][:3]})
    result.sort(key=lambda x: (-x["mentions"], x["name"]))
    (config.RAW / dst).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"raw items {total}, unique candidates {len(result)}")


if __name__ == "__main__":
    main()
