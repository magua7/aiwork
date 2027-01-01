"""候选门店发现：跑一批攻略类查询，把所有结果的标题、摘要、来源站点汇总，供下一步抽取店名。
结果缓存在 data/raw/search/so/，汇总写 data/raw/discovery.json。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src import search_harvest as sh  # noqa: E402

QUERIES = [
    "开封 美食 探店 清单 本地人 常去 老店 地址 人均",
    "开封 必吃 老字号 美食 名单 推荐",
    "开封 老字号 名单 商务局 餐饮",
    "开封 鼓楼夜市 必吃 摊位 推荐 攻略",
    "开封 西司夜市 推荐 摊位 好吃",
    "开封 寺门 东大寺 美食 推荐 清真",
    "开封 早餐 推荐 羊肉汤 驴肉汤 胡辣汤 老店",
    "开封 花生糕 老字号 哪家 正宗 地址",
    "开封 豫菜 老店 又一新 鲤鱼焙面",
    "开封 小吃 一条街 推荐 书店街 大梁门",
    "开封 本地人 推荐 美食 店 不踩雷",
    "开封 灌汤包 哪家 好吃 老店",
    "开封 桶子鸡 哪家 正宗 老店 地址",
    "开封 杏仁茶 炒凉粉 羊肉炕馍 黄焖鱼 哪家好吃",
    "开封 锅贴 老店 哪家 好吃",
    "开封 清真 美食 街 四味菜 羊肉汤 老店",
    "开封 特产 花生糕 桶子鸡 酱菜 豆腐干 哪里买",
    "开封 夜市 攻略 2026 推荐 小吃 价格",
    "开封 汴梁小宋城 清明上河园 里面 吃什么 推荐",
    "开封 人均 50 元 美食 推荐 学生",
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
    config.RAW.mkdir(parents=True, exist_ok=True)
    (config.RAW / "discovery.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total results:", len(rows))


if __name__ == "__main__":
    main()
