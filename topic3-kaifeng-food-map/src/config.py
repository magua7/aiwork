"""全局配置：城市、模型、路径、价格。所有模型都是硅基流动上的免费模型（2027-01-01 价格页核对），Key 只从 .env 读取。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUTS = DATA / "outputs"
FIGURES = ROOT / "figures"
REPORT = ROOT / "report"

CITY = "开封"
CITY_EN = "Kaifeng"
PROVINCE = "河南省"
# 市中心（鼓楼广场附近），只用于地图默认视野
CENTER = (34.7973, 114.3080)
# 市区五个区（OSM 行政区划 relation id），用于判断点位是否落在城区
DISTRICTS = {"鼓楼区": 4568527, "龙亭区": 4568453, "顺河回族区": 4568528, "禹王台区": 4568529, "祥符区": 4568336}

LLM = "THUDM/GLM-Z1-9B-0414"              # 免费推理模型：结构化抽取、改写、推荐解释、对照实验
EMBED_MODEL = "BAAI/bge-m3"               # 免费向量模型
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # 免费重排模型
IMAGE_MODEL = "Kwai-Kolors/Kolors"        # 免费文生图模型（配图）
PRICE = {LLM: (0.0, 0.0), EMBED_MODEL: (0.0, 0.0), RERANK_MODEL: (0.0, 0.0), IMAGE_MODEL: (0.0, 0.0)}

# 人工设定的经济区划：人均价格档（元）
PRICE_TIERS = [("低", 0, 30), ("中", 30, 80), ("高", 80, 10 ** 9)]
