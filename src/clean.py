"""JD 清洗与脱敏：读取 data/raw/*_records.jsonl，产出 data/processed/jd_clean.csv。

处理顺序：
  1. 文本规范化：HTML 实体与标签、空白、全角字符；
  2. 脱敏：网址、邮箱、手机、座机、微信号、QQ 号、联系人姓名、身份证号 → 占位符；
  3. 去重：完全重复 + 近似重复（字符 5-gram MinHash 找候选，Jaccard ≥ 0.8 判重）；
  4. 相关性筛选：只保留"网络工程 / 网络安全"岗位群，分为 S 网络安全、N 网络工程、
     O 运维/技术支持三族（规则见 src/lexicon.py），剔除安检、功能安全、汽车电子等同名不同义的岗位；
  5. 薪资、城市等字段统一格式，按来源与编号排序后输出。
"""
from __future__ import annotations

import argparse
import html
import json
import re
import zlib
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.lexicon import relevance

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

# (名称, 正则, 占位符)。顺序有意义：先去网址，避免网址里的邮箱/号码被分别计数。
PII_RULES = [
    ("网址", re.compile(r"https?://\S+|www\.[A-Za-z0-9.\-]+\.\S+"), "[URL]"),
    ("邮箱", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    ("手机", re.compile(r"(?<!\d)(?:\+?86[\-\s]?)?1[3-9]\d{9}(?!\d)"), "[PHONE]"),
    ("座机", re.compile(r"(?<!\d)0\d{2,3}[\-\s]?\d{7,8}(?!\d)"), "[TEL]"),
    ("微信号", re.compile(
        r"(?:微信|wechat|weixin|vx|wx)\s*(?:号)?\s*[:：是为]?\s*[A-Za-z][A-Za-z0-9_\-]{5,19}", re.I), "[IM]"),
    ("QQ号", re.compile(r"(?<!\d)QQ\s*(?:号)?\s*[:：是为]?\s*\d{5,12}(?!\d)", re.I), "[IM]"),
    ("联系人", re.compile(
        r"(?:联系人|招聘负责人|简历投递至|简历发送至)\s*[:：]?\s*[\u4e00-\u9fa5]{1,4}(?:先生|女士|老师|同学|经理)?"
        r"|联系\s*[:：]?\s*[\u4e00-\u9fa5]{1,4}(?:先生|女士|老师|同学|经理)"), "[CONTACT]"),
    ("身份证", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[IDCARD]"),
]

# 只把全角字母和数字转成半角。中文标点（，：（）！等）同属 U+FF01–FF5E 区块，必须保持原样；
# str.translate 按码点查表，键必须是整数。
_FULLWIDTH = {c: chr(c - 0xFEE0) for c in [*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)]}
_WORKDAYS_PER_MONTH = 21.75


def normalize_text(raw: str | None) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<\s*br\s*/?>|</\s*(p|li|div|tr|h\d)\s*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.translate(_FULLWIDTH)
    lines = [re.sub(r"[ \t\u3000\xa0]+", " ", line).strip(" ;；,，、") for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def deidentify(text: str) -> tuple[str, Counter]:
    masked: Counter = Counter()
    for name, pattern, placeholder in PII_RULES:
        text, n = pattern.subn(placeholder, text)
        if n:
            masked[name] += n
    return text, masked


def _norm_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _shingles(text: str, k: int = 5) -> set[int]:
    key = _norm_key(text)
    return {zlib.crc32(key[i:i + k].encode("utf-8")) for i in range(max(1, len(key) - k + 1))}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def near_duplicate_pairs(texts: list[str], threshold: float = 0.8) -> list[tuple[int, int]]:
    """MinHash + 分段（LSH）找候选对，再用完整集合的 Jaccard 复核。

    哈希用 crc32 而不是内置 hash()，保证不同运行得到相同结果。
    """
    shingle_sets = [_shingles(t) for t in texts]
    signatures = [sorted(s)[:16] for s in shingle_sets]
    bands: dict[tuple, list[int]] = {}
    for idx, sig in enumerate(signatures):
        for b in range(0, len(sig), 4):
            bands.setdefault(tuple(sig[b:b + 4]), []).append(idx)
    candidates = set()
    for members in bands.values():
        if 1 < len(members) <= 30:
            candidates.update(tuple(sorted(pair)) for pair in combinations(members, 2))
    return [(i, j) for i, j in sorted(candidates) if _jaccard(shingle_sets[i], shingle_sets[j]) >= threshold]


def normalize_salary(row: dict) -> tuple[float, float, str]:
    """薪资统一折算为"千元/月"。实习的日薪按每月 21.75 个工作日折算。"""
    text = str(row.get("salary_text") or "")
    if row.get("source") == "nowcoder" and row.get("recruit_type") == "实习" and "元/天" in text:
        lo, hi = row.get("salary_min"), row.get("salary_max")
        if lo and hi and lo < 9_999_999:
            return round(lo * _WORKDAYS_PER_MONTH / 1000, 1), round(hi * _WORKDAYS_PER_MONTH / 1000, 1), "元/天折算"
    m = re.match(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)K", text)
    if m:
        return float(m.group(1)), float(m.group(2)), "K/月"
    return float("nan"), float("nan"), "面议/未标注"


def _load_manual_exclusions() -> dict[tuple[str, str], str]:
    path = ROOT / "config" / "manual_exclusions.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {(str(r.source), str(r.title)): str(r.reason) for r in table.itertuples()}


def load_raw(raw_dir: Path) -> list[dict]:
    records = []
    for path in sorted(raw_dir.glob("*_records.jsonl")):
        with path.open(encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def run(raw_dir: Path = RAW_DIR, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(raw_dir)
    report: dict = {"raw_records": len(raw), "by_source_raw": dict(Counter(r["source"] for r in raw))}

    # 1-2. 规范化与脱敏
    rows = []
    for rec in raw:
        title = normalize_text(rec.get("title")).replace("\n", " ")
        parts = [f"职位名称：{title}"]
        if normalize_text(rec.get("description")):
            parts.append("岗位职责：\n" + normalize_text(rec.get("description")))
        if normalize_text(rec.get("requirements")):
            parts.append("任职要求：\n" + normalize_text(rec.get("requirements")))
        text, masked = deidentify("\n".join(parts))
        rows.append({**rec, "title": title, "text": text, "masked": masked})

    # 3. 去重：完全重复，再近似重复，保留正文最长的一条
    by_key: dict[str, dict] = {}
    for row in rows:
        key = _norm_key(row["text"]) or f"{row['source']}:{row['source_id']}"
        if key not in by_key or len(row["text"]) > len(by_key[key]["text"]):
            by_key[key] = row
    deduped = sorted(by_key.values(), key=lambda r: (r["source"], r["source_id"]))
    report["after_exact_dedup"] = len(deduped)

    dup_of: dict[int, int] = {}
    for i, j in near_duplicate_pairs([r["text"] for r in deduped]):
        keep, drop = (i, j) if len(deduped[i]["text"]) >= len(deduped[j]["text"]) else (j, i)
        dup_of.setdefault(drop, keep)
    kept = [r for idx, r in enumerate(deduped) if idx not in dup_of]
    report["near_duplicates_removed"] = len(dup_of)
    report["after_dedup"] = len(kept)

    # 4. 相关性筛选：S 网络安全 / N 网络工程 / O 运维与技术支持
    for row in kept:
        row["family"], row["relevance_reason"] = relevance(row["title"], row["text"])
    corpus = [r for r in kept if r["family"]]
    excluded = [r for r in kept if not r["family"]]
    report["after_relevance"] = len(corpus)

    # 4b. 人工复核：逐条阅读规则筛出的标题与正文后，把误留的岗位记入 config/manual_exclusions.csv
    manual = _load_manual_exclusions()
    manual_excluded = [r for r in corpus if (r["source"], r["title"]) in manual]
    corpus = [r for r in corpus if (r["source"], r["title"]) not in manual]
    excluded.extend({**r, "relevance_reason": "人工复核剔除：" + manual[(r["source"], r["title"])]} for r in manual_excluded)
    report["manual_excluded"] = len(manual_excluded)
    # 汇总里只记原因分布，不落原始标题（标题里可能带公司名）
    report["excluded_by_reason"] = dict(Counter(r["relevance_reason"].split(";")[0].split("：")[0] for r in excluded))

    # 5. 统一字段并编号
    corpus.sort(key=lambda r: (r["source"], r["source_id"]))
    masked_total: Counter = Counter()
    table = []
    for idx, row in enumerate(corpus, start=1):
        lo, hi, unit = normalize_salary(row)
        masked_total.update(row["masked"])
        cjk = len(re.findall(r"[\u4e00-\u9fff]", row["text"]))
        letters = len(re.findall(r"[A-Za-z]", row["text"]))
        table.append({
            "jd_id": f"JD{idx:04d}",
            "source": row["source"],
            "source_id": row["source_id"],
            "url": row.get("url"),
            "title": row["title"],
            "recruit_type": row.get("recruit_type"),
            "text": row["text"],
            "city": row.get("city"),
            "salary_text": row.get("salary_text"),
            "salary_min_k": lo,
            "salary_max_k": hi,
            "salary_unit": unit,
            "edu_level_site": row.get("edu_level"),
            "work_year_site": row.get("work_year_text"),
            "lang": "zh" if cjk > letters else "en",
            "text_len": len(row["text"]),
            "company_alias": row.get("company_alias"),
            "company_industry": "|".join(row.get("company_industry") or []),
            "company_scale": row.get("company_scale"),
            "company_size": row.get("company_size"),
            "category_name": row.get("category_name"),
            "published_at": row.get("published_at"),
            "scope_family": {"S": "网络安全", "N": "网络工程", "O": "运维/技术支持"}[row["family"]],
            "relevance_reason": row["relevance_reason"],
            "pii_masked": ";".join(f"{k}:{v}" for k, v in sorted(row["masked"].items())),
        })
    df = pd.DataFrame(table)
    df.to_csv(out_dir / "jd_clean.csv", index=False, encoding="utf-8")
    excluded_titles = pd.DataFrame(
        [{"title": r["title"], "source": r["source"], "reason": r["relevance_reason"]} for r in excluded]
    ).sort_values(["source", "title"])
    excluded_titles.to_csv(out_dir / "excluded_by_relevance.csv", index=False, encoding="utf-8")

    report["corpus"] = len(df)
    report["by_source"] = df["source"].value_counts().to_dict()
    report["by_recruit_type"] = df["recruit_type"].value_counts().to_dict()
    report["by_scope_family"] = df["scope_family"].value_counts().to_dict()
    report["pii_masked_total"] = dict(masked_total)
    report["jd_with_pii"] = int(sum(1 for r in corpus if r["masked"]))
    report["text_len"] = {"min": int(df.text_len.min()), "median": float(df.text_len.median()),
                          "max": int(df.text_len.max())} if len(df) else {}
    (out_dir / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗、脱敏、去重与相关性筛选")
    parser.add_argument("--raw", default=str(RAW_DIR))
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    report = run(Path(args.raw), Path(args.out))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
