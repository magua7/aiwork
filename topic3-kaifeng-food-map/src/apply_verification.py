"""把作者填写的《人工核验表》读回来：对“还在营业=是”且填了人均的条目，记录 H 级人工核验值，写 data/processed/human_verified.csv。
（不改动原始来源字段：人工值与来源值并列，冲突时在报告里单独讨论。）"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


def main() -> None:
    p = config.DATA / "verification" / "人工核验表.csv"
    if not p.exists():
        print("还没有核验表：先运行 python -m src.verify_sheet")
        return
    df = pd.read_csv(p, dtype=str).fillna("")
    cols = {c: c for c in df.columns if c.startswith("【请填】")}
    if not cols:
        print("核验表里没有【请填】列")
        return
    out = []
    for _, r in df.iterrows():
        open_ = r.get("【请填】还在营业吗（是/否/不知道）", "").strip()
        price = r.get("【请填】你了解的人均（元）", "").strip()
        grade = r.get("【请填】地道程度（1-5）", "").strip()
        local = r.get("【请填】本地人常去吗（是/否/不知道）", "").strip()
        note = r.get("【请填】备注（地址/价格纠错）", "").strip()
        if not any([open_, price, grade, local, note]):
            continue
        out.append({"id": r["编号"], "name": r["店名"], "still_open": open_, "human_price": price, "authentic_1to5": grade, "local_frequent": local, "note": note})
    out_df = pd.DataFrame(out)
    out_df.to_csv(config.PROCESSED / "human_verified.csv", index=False, encoding="utf-8-sig")
    print("filled rows:", len(out_df))
    # 同步进 dataset.json：H 级标注
    ds_path = config.PROCESSED / "dataset.json"
    data = json.loads(ds_path.read_text(encoding="utf-8"))
    hv = {x["id"]: x for x in out}
    n = 0
    for s in data["stores"]:
        h = hv.get(s["id"])
        if not h:
            continue
        s["human"] = h
        if h["still_open"] == "是" and h["human_price"]:
            try:
                hp = float(h["human_price"])
                s["price_lo"] = s["price_hi"] = hp
                s["price"] = hp
                s["price_grade"] = "H"
                s["price_text"] = (s.get("price_text") or "") + f"；人工核验 {hp:.0f} 元"
                n += 1
            except ValueError:
                pass
        if h["still_open"] == "是":
            s["open_verified"] = True      # 人工确认“在营业”（只代表营业状态，不代表地址 / 价格）
            s["human_open"] = "是"
        elif h["still_open"] == "否":
            s["closed"] = True
            s["human_open"] = "否"
    ds_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("human-open confirmed:", sum(1 for s in data["stores"] if s.get("open_verified")), "| closed:", sum(1 for s in data["stores"] if s.get("closed")))


if __name__ == "__main__":
    main()
