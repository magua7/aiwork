"""生成给作者（开封本地人）填写的“人工核验表”：data/verification/人工核验表.xlsx 与同名 csv。
填写后运行 python -m src.apply_verification，把确认过的条目升级为 H 级（人工核验）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

OUT = config.DATA / "verification"


def main() -> None:
    data = json.loads((config.PROCESSED / "dataset.json").read_text(encoding="utf-8"))
    closed = data.get("closed", [])
    rows = []
    for s in data["stores"]:
        rows.append({"编号": s["id"], "店名": s["name"], "品类": s["category"], "片区": s["area"], "地址（来源）": s["address"], "人均（来源）": s["price"] if s["price"] else "",
                     "评分（点评数）": f"{s['rating']}({s['rating_count']})" if s.get("rating") else "", "招牌（来源）": "、".join(s["dishes"][:6]),
                     "地址等级": s["addr_grade"], "价格等级": s["price_grade"], "坐标精度": s["coord_precision"],
                     "【请填】还在营业吗（是/否/不知道）": "是" if s.get("open_verified") else "", "【请填】你了解的人均（元）": "", "【请填】地道程度（1-5）": "", "【请填】本地人常去吗（是/否/不知道）": "", "【请填】备注（地址/价格纠错）": ""})
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "人工核验表.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT / "人工核验表.xlsx") as w:
        df.to_excel(w, index=False, sheet_name="核验表")
        if closed:
            pd.DataFrame([{"编号": c["id"], "店名": c["name"], "地址（来源）": c["address"], "人工核验": "已停业（作者 2027-01-01 确认），未纳入地图与推荐"} for c in closed]).to_excel(w, index=False, sheet_name="已停业")
        pd.DataFrame({"填写说明": [
            "1. 这是作业 3 的“人工核验”环节：请按你的了解（或打开地图 / 点评 App 查一下）填写【请填】开头的 5 列；不知道就留空或写“不知道”。",
            "2. 写完保存后运行：python -m src.apply_verification；程序会把“还在营业=是 且 你填了人均”的条目升为 H 级人工核验，并把你的人均写入 range。",
            "3. 只需要填你熟悉或愿意查的店，不必全填；填 10–20 家就够支撑报告里的“人工核验”部分。",
            "4. 编号、店名、地址（来源）等前面几列请不要改，它们是程序匹配用的。"]}).to_excel(w, index=False, sheet_name="说明")
    print("verification sheet:", len(df), "rows ->", OUT)


if __name__ == "__main__":
    main()
