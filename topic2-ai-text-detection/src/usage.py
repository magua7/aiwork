"""接口用量与费用汇总：扫描所有落盘的原始请求记录，按模型统计 token 与费用。

费用 = 输入 token × 输入单价 + 输出 token × 输出单价（接口返回的 completion_tokens 已包含推理 token，不重复计）。
单价表在 src/config.py，来源 siliconflow.cn/pricing。

用法：python -m src.usage
"""
from __future__ import annotations

import json

import pandas as pd

from src import config
from src.texts import OUT

RAW_DIRS = ["gen/*", "evade/*", "judge/*", "dna/regen", "watermark/para"]


def records() -> pd.DataFrame:
    rows = []
    for pattern in RAW_DIRS:
        for folder in OUT.glob(pattern):
            if not folder.is_dir():
                continue
            for path in folder.glob("*.json"):
                rec = json.loads(path.read_text(encoding="utf-8"))
                rows.append({"stage": folder.parent.name if folder.parent != OUT else folder.name, "folder": folder.name,
                             "model": rec.get("model") or "", "ok": bool(rec.get("ok")),
                             "prompt_tokens": rec.get("prompt_tokens") or 0, "completion_tokens": rec.get("completion_tokens") or 0})
    return pd.DataFrame(rows)


def table() -> pd.DataFrame:
    df = records()
    if df.empty:
        return df
    agg = df.groupby(["stage", "folder", "model"], dropna=False).agg(requests=("ok", "size"), ok=("ok", "sum"),
                                                                     prompt_tokens=("prompt_tokens", "sum"),
                                                                     completion_tokens=("completion_tokens", "sum")).reset_index()
    price = agg.model.map(lambda m: config.PRICE.get(m, (float("nan"), float("nan"))))
    agg["cost_cny"] = (price.map(lambda p: p[0]) * agg.prompt_tokens + price.map(lambda p: p[1]) * agg.completion_tokens) / 1e6
    return agg.sort_values(["stage", "folder"]).reset_index(drop=True)


def total_cost() -> float:
    t = table()
    return float(t.cost_cny.sum()) if len(t) else 0.0


def main() -> None:
    t = table()
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    print(f"total cost: ¥{t.cost_cny.sum():.3f}" if len(t) else "no records")


if __name__ == "__main__":
    main()
