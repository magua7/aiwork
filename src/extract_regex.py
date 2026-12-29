"""正则基线：不使用大模型，仅靠词表和规则从 JD 中抽取同样的四项信息。

基线故意保持简单——字符串匹配 + 少量优先级规则——用来回答一个问题：
在统一的技能词表下，开源大模型相对"纯规则"能带来多少提升，以及各自的错误长什么样。
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

from src.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
ROLES = ["安全攻防研究", "安全研发", "安全运营服务", "安全管理合规", "网络工程", "运维/技术支持", "其他"]
EXP_CLASSES = ["不限", "应届/在校", "1-3年", "3-5年", "5年以上", "未提及"]
EDU_LEVELS = ["不限", "大专", "本科", "硕士", "博士", "未提及"]

# 岗位类别规则：按顺序匹配职位名称，先命中者生效。
# 第 4 条是兜底——标题带"安全"但看不出细分方向时，归入数量最多的安全运营服务类。
ROLE_RULES = [
    ("安全攻防研究", r"渗透|攻防|红队|蓝队|漏洞|安全研究|逆向|二进制|木马|病毒|安全分析|安全测试|攻防"),
    ("安全研发", r"安全研发|安全开发|安全系统开发|安全软件|数据安全|隐私|密码|安全算法|AI安全|大模型安全"
                 r"|终端安全|应用安全|代码审计|安全技术|安全产品"),
    ("安全管理合规", r"合规|安全管理|审计|等保|测评|咨询|解决方案|售前|安全建设|安全体系"),
    ("安全运营服务", r"安全"),
    ("网络工程", r"网络工程师|网络运维|网络研发|网络规划|数通|数据通信|无线网络|网络技术|基础网络"
                 r"|光和数据通信|高性能网络|网络设备|IT网络"),
    ("运维/技术支持", r"运维|技术支持|IT|系统|实施|SRE|云|DevOps|网管|桌面"),
]

_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_YEAR_ABOVE = re.compile(r"(?<!\d)(\d{1,2}|[一二两三四五六七八九十])\s*年(?:及|或)?以?上")
_YEAR_RANGE = re.compile(r"(?<!\d)(\d{1,2})\s*[-~至到]\s*(\d{1,2})\s*年")
_CN_YEAR = re.compile(r"([一二两三四五六七八九十])\s*年")


def _to_int(token: str) -> int:
    return int(token) if token.isdigit() else _CN_DIGITS[token]


def exp_class_from_years(years: int) -> str:
    if years <= 0:
        return "不限"
    if years <= 2:
        return "1-3年"
    if years <= 4:
        return "3-5年"
    return "5年以上"


def baseline_role(title: str) -> str:
    for role, pattern in ROLE_RULES:
        if re.search(pattern, title, re.I):
            return role
    return "其他"


def baseline_education(text: str) -> str:
    """取 JD 中出现的最低学历要求；出现多个时取最低，例如"本科及以上，硕士优先"记为本科。"""
    if re.search(r"学历不限|不限学历|学历要求不限|对学历无要求", text):
        return "不限"
    if re.search(r"大专|专科|高职", text):
        return "大专"
    if "本科" in text:
        return "本科"
    if re.search(r"硕士|研究生", text):
        return "硕士"
    if "博士" in text:
        return "博士"
    return "未提及"


def baseline_experience(text: str, recruit_type: str) -> str:
    """有"N年以上"或"N-M年"就按最小年数归类，否则看是否面向应届生/在校生。"""
    if re.search(r"(工作)?(经验|年限)不限|不限(工作)?(经验|年限)|无经验要求", text):
        return "不限"
    years = [_to_int(m.group(1)) for m in _YEAR_ABOVE.finditer(text)]
    years += [int(m.group(1)) for m in _YEAR_RANGE.finditer(text)]
    years += [_CN_DIGITS[m.group(1)] for m in _CN_YEAR.finditer(text)]
    years = [y for y in years if 0 < y < 40]
    if years:
        return exp_class_from_years(min(years))
    if re.search(r"应届|在校生|实习生|届毕业生|届校招|毕业生|校招", text) or recruit_type in ("校招", "实习"):
        return "应届/在校"
    return "未提及"


def predict(df: pd.DataFrame) -> pd.DataFrame:
    taxonomy = load_taxonomy()
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "jd_id": row["jd_id"],
            "role": baseline_role(row["title"]),
            "education": baseline_education(row["text"]),
            "exp_class": baseline_experience(row["text"], row["recruit_type"]),
            "skills": ";".join(taxonomy.match(row["text"])),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="正则基线抽取")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "jd_clean.csv"))
    parser.add_argument("--out", default=str(ROOT / "data" / "outputs" / "regex_pred.csv"))
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    pred = predict(df)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.out, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    n_skills = pred["skills"].str.split(";").map(lambda xs: len([x for x in xs if x]))
    print({"jds": len(pred), "skills_per_jd_mean": round(float(n_skills.mean()), 2),
           "role_dist": pred["role"].value_counts().to_dict()})


if __name__ == "__main__":
    main()
