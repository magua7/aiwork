"""基础自检：数据集完整性、工具函数、产物文件存在性。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_dataset():
    data = json.loads((ROOT / "data" / "processed" / "dataset.json").read_text(encoding="utf-8"))
    stores, dishes = data["stores"], data["dishes"]
    assert len(stores) >= 55 and len(dishes) >= 30
    for s in stores:
        assert 34.4 < s["lat"] < 35.2 and 114.0 < s["lon"] < 114.9, (s["name"], s["lat"], s["lon"])
        assert s["name"] and s["category"] and s["area"]
        if s["price"] is not None:
            assert 3 <= s["price"] <= 600
    assert sum(1 for s in stores if s["price"]) >= 28
    assert sum(1 for s in stores if s["rating"]) >= 24


def test_parse_price():
    from src.build_dataset import parse_price
    assert parse_price("人均8–12元") == (8.0, 12.0)
    assert parse_price("人均约56元") == (56.0, 56.0)
    assert parse_price("25块钱一笼") is None
    assert parse_price("¥55/人") == (55.0, 55.0)


def test_street_of():
    from src.build_dataset import street_of
    assert street_of("鼓楼区寺后街8号") == "寺后街"
    assert street_of("顺河回族区穆家桥街5号") == "穆家桥街"
    assert street_of("西司门街道大坑沿街80号") == "大坑沿街"
    # 没有门牌号的描述性地址不做街道级地理编码（返回空，走片区兜底）
    assert street_of("金耀路首座时代") == ""
    assert street_of("河南省开封市顺河回族区穆家桥六号楼") == ""


def test_violations():
    from src.personas import PERSONAS
    from src.recommend import violations
    p07 = next(p for p in PERSONAS if p["id"] == "P07")
    halal_store = {"name": "马豫兴(宋都御街店)", "branch": "", "dishes": ["桶子鸡"], "types": [], "signals": [], "price": 42, "halal": True, "category": "老字号", "dish_keys": ["tongziji"]}
    assert "非清真" not in violations(halal_store, p07)
    non_halal = dict(halal_store, name="第一楼", halal=False)
    assert "非清真" in violations(non_halal, p07)
    p01 = next(p for p in PERSONAS if p["id"] == "P01")
    spicy = {"name": "某胡辣汤", "branch": "", "dishes": ["胡辣汤"], "types": [], "signals": [], "price": 10, "halal": False, "category": "汤馆早餐", "dish_keys": ["hulaotang"]}
    assert any(v.startswith("忌口") for v in violations(spicy, p01))
    assert "预算" in violations(dict(spicy, price=99), p01)


def test_extract_json():
    from src.llm import extract_json
    assert extract_json('前面的话\n```json\n[{"id": "A", "score": 1}]\n```\n后面') == [{"id": "A", "score": 1}]
    assert extract_json('{"a": {"b": 1}}') == {"a": {"b": 1}}
    assert extract_json("没有 JSON") is None


def test_outputs_exist():
    for rel in ["data/outputs/rec_eval.csv", "data/outputs/rec_top10.json", "data/outputs/halluc_results.json",
                "data/outputs/culture.json", "data/outputs/route.json", "figures/food_map.html", "figures/fig_poster.png"]:
        assert (ROOT / rel).exists(), rel
