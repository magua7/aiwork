"""所有检测器共用的文本处理：Markdown 转纯文本、检测端预处理（防御）、分句、字符 n-gram。

设计说明：
  * AI 回答常带 Markdown 列表、加粗、标题等格式，人类回答多为纯段落。格式本身就是一种“AI 痕迹”，
    但它太容易被去掉，所以主实验统一先转成纯文本再比较（to_plain），并在报告里单独量化“只靠格式能检出多少”。
  * defend() 是检测端的预处理：Unicode 规范化（NFKC 可把 CJK 兼容区的同形字还原）+ 删除零宽 / 控制字符，
    用来验证“同形字、零宽字符”这类隐形扰动能否被一行预处理化解。
"""
from __future__ import annotations

import re
import unicodedata

TERMINAL = "。！？；…”’」』）)!?;:："          # 行尾遇到这些字符时不再补句号
_LIST_MARKER = re.compile(r"^(?:[-*•·▪◦]|\d{1,2}[.、)）．]|[(（]\d{1,2}[)）]|[①②③④⑤⑥⑦⑧⑨⑩]|"
                          r"[一二三四五六七八九十]{1,2}[、.．)]|第[一二三四五六七八九十]{1,2}[，、.:：]?)\s*")
_EMPHASIS = re.compile(r"\*{1,3}|`{1,3}|~{2}|<br\s*/?>")
_HEADING = re.compile(r"^#{1,6}\s*")
_HR = re.compile(r"^[-=*_~—–\s]{3,}$")
_SENT_END = re.compile(r"[。！？；!?;][”’」』）)\]]*")
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u00ad\ufeff\u180e]")
_PUNCT_MAP = str.maketrans({",": "，", ":": "：", ";": "；", "?": "？", "!": "！", "(": "（", ")": "）"})
CJK = r"\u4e00-\u9fff"


def to_plain(text: str) -> str:
    """Markdown / 列表 / 标题 → 纯文本。列表项之间按原换行断句：行尾没有终止标点就补句号。"""
    text = (text or "").replace("\u3000", " ").replace("\r", "")
    lines = []
    for raw in text.split("\n"):
        line = _HEADING.sub("", _EMPHASIS.sub("", raw)).strip()
        if not line or _HR.match(line):
            continue
        line = _LIST_MARKER.sub("", line).strip()
        if line:
            lines.append(line)
    out = ""
    for line in lines:
        if out and out[-1] not in TERMINAL:
            out += "。"
        out += line
    out = " ".join(out.split())
    # 去掉所有与汉字（含中文标点）相邻的空格：句号后的空格、中英文之间的空格都是排版习惯（HC3 人类回答与 Qwen 的习惯不同），
    # 不是写作风格；不去掉的话 n-gram 分类器会把“。 ”“ ”当成最强的人类指示特征。
    return _CJK_SPACE.sub("", out)


_CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+|\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])")


def defend(text: str) -> str:
    """检测端预处理：NFKC 规范化、删除零宽 / 控制字符、把半角标点换成对应的中文标点。"""
    text = unicodedata.normalize("NFKC", text or "")
    return _INVISIBLE.sub("", text).translate(_PUNCT_MAP)


def sentences(text: str) -> list[str]:
    """按终止标点分句，闭合引号跟随前一句。"""
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        seg = text[start:m.end()].strip()
        if seg:
            out.append(seg)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def char_ngrams(text: str, n: int) -> list[str]:
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def has_markdown(text: str) -> bool:
    """原始文本是否带 Markdown 列表、加粗、标题等格式。"""
    return bool(re.search(r"^\s*(?:[-*•]|\d{1,2}[.、)])\s+\S|\*\*|^#{1,6}\s|^\s*[-=*_]{3,}\s*$", text or "", flags=re.M))


def homoglyph_map() -> dict[str, str]:
    """规范汉字 → CJK 兼容区（U+F900–U+FA6D）里的同形字；字形完全相同，码点不同。"""
    table = {}
    for cp in range(0xF900, 0xFA70):
        ch = chr(cp)
        canon = unicodedata.normalize("NFKC", ch)
        if canon != ch and len(canon) == 1:
            table[canon] = ch
    return table
