"""实验配置：生成器、改写者、判别器与单价集中在这里，其他模块只引用常量。

预算说明：用户给接口账户充值 10 元，要求控制花费。主生成器用 Qwen/Qwen3.6-35B-A3B（用户指定），
它输出单价较高，所以改写与判别尽量用便宜的 Qwen3.5-9B 与免费的 GLM-Z1；向量化 bge-m3 免费。
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MAIN = "qwen36"                                   # 主生成器代号
MAIN_MODEL = "Qwen/Qwen3.6-35B-A3B"
CHEAP = "Qwen/Qwen3.5-9B"                         # 次生成器（已有样本）、低成本改写者 / 判别器
FREE = "THUDM/GLM-Z1-9B-0414"                     # 免费的推理模型（跨模型家族）
EMBED_MODEL = "BAAI/bge-m3"

# 元 / 百万 token：（输入, 输出），来源 siliconflow.cn/pricing（2026-12-31 查）
PRICE = {MAIN_MODEL: (1.80, 10.80), CHEAP: (0.50, 4.00), "Qwen/Qwen3.5-27B": (0.60, 4.80), FREE: (0.0, 0.0), EMBED_MODEL: (0.0, 0.0),
         "Qwen/Qwen2.5-7B-Instruct": (0.0, 0.0)}

# 划分规模（按领域分层，题号前缀与原划分一致，所以已生成的 Qwen3.5-9B 样本可以直接复用）
SPLIT_SIZES = {"test": 220, "dev": 120, "train": 400}
