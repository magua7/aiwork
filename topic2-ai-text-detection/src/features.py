"""风格计量特征（stylometry）：把“AI 味”拆成可解释的统计量。

每个特征都是“每 100 字出现次数”或“比例”，便于在报告里直接解读逻辑回归系数。
词表是手工整理的中文写作中常见的连接词、AI 腔套话、口语词，依据见报告第 2 节（Gehrmann 等 2019、
Vasilatos 等 2023、Yang 等 2023 等用到的词面与结构特征）。
"""
from __future__ import annotations

import math
import re
from collections import Counter

from src.textutil import CJK, char_ngrams, sentences

CONNECTORS = ["首先", "其次", "再次", "然后", "最后", "另外", "此外", "同时", "总之", "综上", "综上所述", "总而言之",
              "总的来说", "因此", "所以", "但是", "不过", "然而", "并且", "而且", "例如", "比如", "譬如", "一方面", "另一方面",
              "不仅", "从而", "进而", "以便", "以免", "与此同时", "也就是说", "换言之", "尤其是", "特别是", "更重要的是"]
AI_PHRASES = ["值得注意的是", "需要注意的是", "需要强调的是", "总的来说", "总而言之", "综上所述", "总的说来", "在一定程度上",
              "有效地", "显著地", "更好地", "不仅如此", "与此同时", "除此之外", "可以说", "毫无疑问", "众所周知", "简而言之",
              "换句话说", "让我们", "值得一提的是", "总体而言", "整体而言", "具体来说", "具体而言", "旨在", "致力于", "助力",
              "赋能", "起着", "扮演着", "重要角色", "奠定了", "提供了有力", "重要意义", "极大地", "发挥着", "至关重要",
              "从而", "进而", "以便", "确保", "此外", "然而", "综上", "总之", "最后"]
COLLOQUIAL = ["其实", "说白了", "讲真", "说实话", "感觉", "反正", "咋", "啥", "蛮", "挺", "呀", "呢", "啊", "嘛", "吧", "哈",
              "哎", "哟", "啦", "喔", "嘞", "嗯", "诶"]
FIRST_PERSON = ["我", "我们", "本人", "个人", "笔者", "自己"]
SECOND_PERSON = ["你", "您", "你们", "大家"]
MODAL = ["可以", "能够", "可能", "应该", "需要", "建议", "通常", "往往", "一般", "或许", "大概"]
HEDGES = ["可能", "也许", "大概", "或许", "似乎", "相对来说", "比较", "通常", "往往"]
NUMERAL_LIST = re.compile(r"第[一二三四五六七八九十]+|[一二三四五六七八九十]是|其[一二三四五六七八九十]|^第")


def _rate(text: str, needle: str) -> float:
    if not needle:
        return 0.0
    return 100.0 * text.count(needle) / max(len(text), 1)


def _any_rate(text: str, words: list[str]) -> float:
    return 100.0 * sum(text.count(w) for w in words) / max(len(text), 1)


def stylometric(text: str) -> dict[str, float]:
    """输入 to_plain() 之后的纯文本。返回特征字典。"""
    n = max(len(text), 1)
    sents = sentences(text)
    lens = [len(s) for s in sents] or [n]
    mean_len = sum(lens) / len(lens)
    std_len = math.sqrt(sum((x - mean_len) ** 2 for x in lens) / len(lens))
    chars = [c for c in text if c.strip()]
    counter = Counter(chars)
    entropy = -sum(v / len(chars) * math.log2(v / len(chars)) for v in counter.values()) if chars else 0.0
    grams2, grams4, grams6 = char_ngrams(text, 2), char_ngrams(text, 4), char_ngrams(text, 6)
    c2, c4, c6 = Counter(grams2), Counter(grams4), Counter(grams6)
    starts = [s[:2] for s in sents]
    cjk = re.findall(f"[{CJK}]", text)
    return {
        "log_len": math.log(n),
        "sent_len_mean": mean_len,
        "sent_len_cv": std_len / mean_len if mean_len else 0.0,
        "short_sent_ratio": sum(1 for x in lens if x <= 15) / len(lens),
        "long_sent_ratio": sum(1 for x in lens if x >= 50) / len(lens),
        "comma_per_100": 100.0 * text.count("，") / n,
        "dun_per_100": 100.0 * text.count("、") / n,
        "period_per_100": 100.0 * text.count("。") / n,
        "colon_per_100": 100.0 * text.count("：") / n,
        "paren_per_100": 100.0 * text.count("（") / n,
        "quote_per_100": 100.0 * text.count("“") / n,
        "excl_per_100": 100.0 * text.count("！") / n,
        "ques_per_100": 100.0 * text.count("？") / n,
        "connector_per_100": _any_rate(text, CONNECTORS),
        "ai_phrase_per_100": _any_rate(text, AI_PHRASES),
        "colloquial_per_100": _any_rate(text, COLLOQUIAL),
        "first_person_per_100": _any_rate(text, FIRST_PERSON),
        "second_person_per_100": _any_rate(text, SECOND_PERSON),
        "modal_per_100": _any_rate(text, MODAL),
        "hedge_per_100": _any_rate(text, HEDGES),
        "numeral_struct": 100.0 * len(NUMERAL_LIST.findall(text)) / n,
        "digit_per_100": 100.0 * sum(c.isdigit() for c in text) / n,
        "latin_per_100": 100.0 * sum(c.isascii() and c.isalpha() for c in text) / n,
        "space_per_100": 100.0 * text.count(" ") / n,
        "char_ttr": len(counter) / len(chars) if chars else 0.0,
        "char_entropy": entropy,
        "repeat2": 1.0 - len(c2) / max(len(grams2), 1),
        "repeat4": sum(v - 1 for v in c4.values() if v > 1) / max(len(grams4), 1),
        "repeat6": sum(v - 1 for v in c6.values() if v > 1) / max(len(grams6), 1),
        "cjk_ratio": len(cjk) / n,
        "start_diversity": len(set(starts)) / len(starts),
        "mean_cjk_run": (lambda runs: sum(runs) / len(runs) if runs else 0.0)([len(m) for m in re.findall(f"[{CJK}]+", text)]),
    }


def feature_names() -> list[str]:
    return list(stylometric("这是一段用于确定特征顺序的示例文字。它有两个句子！"))


LABELS = {
    "log_len": "文本长度（对数）", "sent_len_mean": "平均句长", "sent_len_cv": "句长变异系数", "short_sent_ratio": "短句（≤15 字）比例",
    "long_sent_ratio": "长句（≥50 字）比例", "comma_per_100": "逗号密度", "dun_per_100": "顿号密度", "period_per_100": "句号密度",
    "colon_per_100": "冒号密度", "paren_per_100": "括号密度", "quote_per_100": "引号密度", "excl_per_100": "叹号密度",
    "ques_per_100": "问号密度", "connector_per_100": "连接词密度", "ai_phrase_per_100": "AI 腔套话密度", "colloquial_per_100": "口语词密度",
    "first_person_per_100": "第一人称密度", "second_person_per_100": "第二人称密度", "modal_per_100": "情态词密度", "hedge_per_100": "模糊限制语密度",
    "numeral_struct": "序数结构密度", "digit_per_100": "数字密度", "latin_per_100": "拉丁字母密度", "space_per_100": "空格密度",
    "char_ttr": "字符型例比", "char_entropy": "字符熵", "repeat2": "二元组重复率", "repeat4": "四元组重复率", "repeat6": "六元组重复率",
    "cjk_ratio": "汉字占比", "start_diversity": "句首多样性", "mean_cjk_run": "平均连续汉字长度",
}
