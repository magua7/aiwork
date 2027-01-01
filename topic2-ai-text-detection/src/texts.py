"""把所有待检测文本汇成一张表 data/outputs/texts.csv，后续所有检测器都只读这张表。

每行 = 一条待测文本，tid 唯一。列：
  qid / split / domain       来自 HC3 的题号、划分、领域
  generator                  human（HC3 人类回答）、qwen9b 等模型代号、gpt2023（HC3 自带 ChatGPT 回答）
  variant                    base 或规避手段代号（见 src/evade.py）
  text                       原始文本
  plain                      去 Markdown 后的纯文本（检测器默认输入）
  defended                   plain 再做检测端预处理（NFKC + 去零宽字符），用于验证对隐形扰动的防御
  label                      human / ai / mixed（见下方规则）

标签规则：AI 文本里混入 ≤30% 人类句子仍记为 ai；50% 对半的记为 mixed；人类文本混入 ≤30% AI 句子仍记为 human。
"""
from __future__ import annotations

import pandas as pd

from src import config, data_hc3, evade
from src.textutil import defend, to_plain

ROOT = data_hc3.ROOT
OUT = ROOT / "data" / "outputs"
TEXTS = OUT / "texts.csv"


def _label(generator: str, variant: str) -> str:
    if variant in ("e7_hybrid50", "hmix50"):
        return "mixed"
    return "human" if generator == "human" else "ai"


def _frame(pairs: pd.DataFrame, answers: pd.DataFrame | None, evade_api: pd.DataFrame | None) -> pd.DataFrame:
    rows = []

    def add(qid, split, domain, generator, variant, text):
        plain = to_plain(text)
        if len(plain) < 30:
            return
        rows.append({"tid": f"{qid}:{generator}:{variant}", "qid": qid, "split": split, "domain": domain, "generator": generator,
                     "variant": variant, "text": text, "plain": plain, "defended": defend(plain), "label": _label(generator, variant)})

    for r in pairs.itertuples():
        add(r.qid, r.split, r.domain, "human", "base", r.human)
        if r.split != "pool" and isinstance(r.hc3_chatgpt, str) and 100 <= len(r.hc3_chatgpt) <= 1500:
            add(r.qid, r.split, r.domain, "gpt2023", "base", r.hc3_chatgpt)
    if answers is not None:
        for r in answers[answers.ok].itertuples():
            add(r.qid, r.split, r.domain, r.generator, "base", r.text)
    test = pairs[pairs.split == "test"]
    human = test.set_index("qid").human
    main = answers[(answers.generator == config.MAIN) & answers.ok].set_index("qid").text if answers is not None else pd.Series(dtype=str)
    rule = {"e4_typo": evade.typo_attack, "e5_homoglyph": evade.homoglyph_attack}
    for qid in test.qid:
        if qid not in human.index:
            continue
        domain = test.loc[test.qid == qid, "domain"].iloc[0]
        for variant, fn in rule.items():
            add(qid, "test", domain, "human", variant, fn(human[qid], evade.rng_for(qid, f"human:{variant}")))
        if qid not in main.index:
            continue
        for variant, fn in rule.items():
            add(qid, "test", domain, config.MAIN, variant, fn(main[qid], evade.rng_for(qid, variant)))
        for variant, frac in (("e7_hybrid30", 0.3), ("e7_hybrid50", 0.5)):
            add(qid, "test", domain, config.MAIN, variant, evade.mix(main[qid], human[qid], frac, evade.rng_for(qid, variant)))
        for variant, frac in (("hmix30", 0.3), ("hmix50", 0.5)):
            add(qid, "test", domain, "human", variant, evade.mix(human[qid], main[qid], frac, evade.rng_for(qid, variant)))
    if evade_api is not None:
        domain_of = test.set_index("qid").domain
        for r in evade_api[evade_api.ok].itertuples():
            add(r.qid, "test", domain_of[r.qid], config.MAIN, r.variant, r.text)
    return pd.DataFrame(rows).drop_duplicates("tid").reset_index(drop=True)


def build() -> pd.DataFrame:
    pairs = pd.read_csv(data_hc3.OUT)
    answers = pd.read_csv(OUT / "ai_answers.csv") if (OUT / "ai_answers.csv").exists() else None
    evade_api = pd.read_csv(OUT / "evade_api.csv") if (OUT / "evade_api.csv").exists() else None
    texts = _frame(pairs, answers, evade_api)
    texts.to_csv(TEXTS, index=False, encoding="utf-8")
    return texts


if __name__ == "__main__":
    table = build()
    print(len(table), "rows")
    print(table.groupby(["split", "label"]).size().to_string())
    print(table.groupby(["generator", "variant"]).size().to_string())
