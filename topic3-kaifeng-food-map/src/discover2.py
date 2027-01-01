"""第二轮候选发现：更具体的区域 / 品类查询。结果同样缓存在 data/raw/search/so/，汇总写 data/raw/discovery2.json。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src import search_harvest as sh  # noqa: E402

QUERIES = [
    "开封 夜市 必吃 清单 店名 小虎炒凉粉 张杰杏仁茶",
    "开封 东大寺门 食品街 店 推荐 四味菜 羊肉汤 桶子鸡 花生糕",
    "开封 化三驴肉汤 地址 人均",
    "开封 闪味胡辣汤 地址 人均",
    "开封 白凤杰花生糕 地址",
    "开封 穆家烧鸡桶子鸡 地址",
    "开封 晋阳豫 糕点 老字号 地址",
    "开封 老五美 酱菜 酱红萝卜 地址",
    "开封 东京大饭店 开封饭店 豫菜 地址 人均",
    "开封 河南大学 附近 好吃 的 店 推荐",
    "开封 铁塔 公园 附近 美食 推荐 店",
    "开封 徐府街 美食 推荐",
    "开封 汴京桥 夜市 推荐",
    "开封 书店街 好吃 的 店 推荐",
    "开封 大梁门 美食 推荐 店",
    "开封 西司夜市 黄焖鱼 杏仁茶 摊位 店名",
    "开封 清真 羊肉汤 老店 推荐 本地人",
    "开封 烩面 好吃 的 店 推荐",
    "开封 烧烤 好吃 的 店 推荐 本地人",
    "开封 甜品 甜点 好吃 的 店 冰糖梨水 江米甜酒",
    "开封 学生 便宜 好吃 小吃 店 推荐 人均 20",
    "开封 带父母 吃饭 推荐 餐厅 豫菜 人均",
    "开封 小宋城 里面 吃什么 店 推荐",
    "开封 鼓楼 区 好吃 的 馆子 推荐 本地人 常去",
]


def main() -> None:
    rows: list[dict] = []
    for i, q in enumerate(QUERIES, 1):
        try:
            res = sh.search_so(q)
        except RuntimeError as exc:
            print("STOPPED:", exc)
            break
        rows.extend(res)
        print(f"[{i}/{len(QUERIES)}] {q}: {len(res)} results", flush=True)
    (config.RAW / "discovery2.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total results:", len(rows))


if __name__ == "__main__":
    main()
