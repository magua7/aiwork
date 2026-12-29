"""技能词表的加载与正则匹配。

词表在 config/skill_taxonomy.json。每个技能有若干触发词（aliases），
这里把它们编译成正则：纯英文数字的触发词两侧加字母数字边界，
避免 "ips" 误中 "eclipse"、"git" 误中 "digital"；中文触发词按子串匹配。
同一个匹配函数既产生正则基线的预测，也为提示词生成"技能清单"。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = ROOT / "config" / "skill_taxonomy.json"

# 只把全角字母和数字转成半角。中文标点（，：（）！等）同属 U+FF01–FF5E 区块，必须保持原样，所以不能整段转换。
# str.translate 按码点（整数）查表，键必须是 int。
_FULLWIDTH = {c: chr(c - 0xFEE0) for c in [*range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)]}
_ASCII_ONLY = re.compile(r"[a-z0-9#+./_\- ]+")


def normalize(text: str) -> str:
    """小写、全角转半角、去掉标点两侧的空白，使 tcp / ip 与 tcp/ip 这类写法一致。"""
    text = (text or "").lower().translate(_FULLWIDTH)
    text = re.sub(r"\s*([/+\-#.&|])\s*", r"\1", text)
    return re.sub(r"\s+", " ", text)


def _compile_alias(alias: str) -> str:
    alias = normalize(alias)
    if _ASCII_ONLY.fullmatch(alias):
        return rf"(?<![a-z0-9]){re.escape(alias.strip())}(?![a-z])"
    return re.escape(alias)


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    category: str
    aliases: tuple[str, ...]
    patterns: tuple[str, ...] = ()
    regex: re.Pattern = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parts = [_compile_alias(a) for a in self.aliases] + list(self.patterns)
        object.__setattr__(self, "regex", re.compile("|".join(parts), re.IGNORECASE))

    def matches(self, text: str) -> bool:
        return bool(self.regex.search(text))

    def find_evidence(self, text: str) -> tuple[str, int, int] | None:
        """找出文本里第一个命中的触发词及其位置（文本需已 normalize），用于误差分析。"""
        for alias in self.aliases:
            m = re.search(_compile_alias(alias), text, re.IGNORECASE)
            if m:
                return alias, m.start(), m.end()
        for pattern in self.patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                return f"pattern:{pattern}", m.start(), m.end()
        return None


@dataclass(frozen=True)
class Taxonomy:
    version: str
    categories: dict[str, str]
    skills: tuple[Skill, ...]

    @property
    def by_id(self) -> dict[str, Skill]:
        return {s.id: s for s in self.skills}

    def match(self, text: str) -> list[str]:
        """返回文本中命中的技能 id（按词表顺序）。"""
        norm = normalize(text)
        return [s.id for s in self.skills if s.regex.search(norm)]

    def prompt_block(self, hints_per_skill: int = 5) -> str:
        """生成提示词里的技能清单：按类别分组，每个技能给 id、名称和少量触发词示例。"""
        lines, current = [], None
        for skill in self.skills:
            if skill.category != current:
                current = skill.category
                lines.append(f"【{self.categories.get(current, current)}】")
            hints = [a for a in skill.aliases if len(a) >= 2][:hints_per_skill]
            example = "、".join(hints) if hints else "见名称"
            lines.append(f"{skill.id}：{skill.name}——如 {example}")
        return "\n".join(lines)

    def technical_ids(self) -> list[str]:
        """证书与通用素养之外的技术技能，用于技术技能频率统计。"""
        return [s.id for s in self.skills if s.category not in ("cert", "soft")]


@lru_cache(maxsize=1)
def load_taxonomy(path: str | Path = TAXONOMY_PATH) -> Taxonomy:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    skills = tuple(
        Skill(s["id"], s["name"], s["category"], tuple(s["aliases"]), tuple(s.get("patterns", [])))
        for s in raw["skills"]
    )
    return Taxonomy(raw.get("version", "?"), raw["categories"], skills)
