"""“去 AI 味”规避手段：模型改写类走接口（原始返回落盘、断点续跑），规则扰动类本地确定性生成。

手段编号与 docs/plan.md 第 4 节一致：
  e1_para        通用同义改写
  e2_deai        “去 AI 味”提示词改写（改写模型默认 Qwen/Qwen3.5-9B；e2_deai27b 换用 27B，看改写者更强是否更难检出）
  e3_style       风格迁移：给两条人类回答当范例，让模型用相近口吻重新回答原题
  e4_typo        模拟人工笔误（同音 / 形近字、漏字、的地得混用、标点改动、口语插入）
  e5_homoglyph   同形字（CJK 兼容区）替换 + 零宽字符插入，人眼不可见
  e6_roundtrip   回译 中→英→中
  e7_hybrid30/50 人机混合：把 AI 回答里 30% / 50% 的句子换成同一题的人类回答里的句子
  hmix30/50      反向混合：人类回答为主体，混入 30% / 50% 的 AI 句子（用于“部分使用 AI”的分析）
规则类手段对人类文本同样施加（e4 / e5 / hmix），用来观察误报率随扰动的变化。

用法：python -m src.evade            # 生成全部需要接口的手段
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re

import pandas as pd

from src import config, data_hc3
from src.llm import run_jobs
from src.textutil import homoglyph_map, sentences, to_plain

ROOT = data_hc3.ROOT
OUT = ROOT / "data" / "outputs"
EVADE_DIR = OUT / "evade"
MAIN = config.MAIN
# 每种手段使用的改写模型：为了控制费用，“去 AI 味”提示词改写用主模型（用户指定的 Qwen3.6-35B-A3B）和便宜的 9B 各做一份，
# 风格迁移用 9B，通用同义改写和回译用免费的 GLM-Z1。
REWRITERS = {"e1_para": config.FREE, "e2_deai": config.MAIN_MODEL, "e2_deai9b": config.CHEAP, "e3_style": config.CHEAP,
             "e6_roundtrip": config.FREE}
API_VARIANTS = tuple(REWRITERS)
RULE_VARIANTS = ("e4_typo", "e5_homoglyph", "e7_hybrid30", "e7_hybrid50", "hmix30", "hmix50")
EVARIANTS = ("e1_para", "e2_deai", "e2_deai9b", "e3_style", "e4_typo", "e5_homoglyph", "e6_roundtrip", "e7_hybrid30", "e7_hybrid50")


def thinking_for(model: str) -> bool | None:
    return None if model == config.FREE else False

PARA = "请改写下面这段文字：保持原意，换一种说法。只输出改写后的正文，不要解释，不要加标题和列表。"
DEAI = ("请把下面这段文字改写成像一位普通网友自己写出来的回答，去掉“AI 味”。要求：\n"
        "1. 不要分点、不要小标题、不要“首先 / 其次 / 最后 / 总之 / 综上所述”这类套话；\n"
        "2. 句子长短错落，可以有短句、口语和不那么工整的表达；\n"
        "3. 用词自然，少用四字套话和空泛的形容词，尽量说得具体一点；\n"
        "4. 可以带一点个人语气（比如“我觉得”“其实”），像在跟人聊天；\n"
        "5. 保持原意和信息量，不要新增编造的事实。\n"
        "只输出改写后的正文，不要解释。")
TO_EN = "把下面这段中文翻译成地道、自然的英文，只输出译文。"
TO_ZH = "把下面这段英文翻译成自然、口语化的中文，只输出译文。"
STYLE_TMPL = ("下面是某位答主回答另外两个问题时的原文。请模仿这位答主的语气、句长和用词习惯，回答最后一个问题。"
              "篇幅约 {n} 字，直接写出回答正文，不要复述问题。\n\n"
              "回答一（问题：{q1}）：\n{a1}\n\n回答二（问题：{q2}）：\n{a2}\n\n请回答（问题：{q}）：")

CONFUSABLES = {"的": "地得", "地": "的得", "得": "的地", "在": "再", "再": "在", "以": "已", "已": "以", "做": "作", "作": "做",
               "那": "哪", "像": "象", "即": "既", "既": "即", "常": "长", "须": "需", "需": "须", "进": "近", "由": "尤",
               "制": "治", "帐": "账", "座": "坐", "拌": "绊", "倍": "备", "竟": "竞", "响": "想", "燥": "躁", "辨": "辩"}
FILLERS = ["其实，", "反正", "就是", "嘛。", "吧。", "啊，", "说实话，", "我觉得", "怎么说呢，"]


def rng_for(qid: str, variant: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{qid}:{variant}".encode()).hexdigest()[:12], 16))


def typo_attack(text: str, rng: random.Random) -> str:
    """模拟人工笔误：约 2% 的字换成同音 / 形近字、约 2% 的字漏掉、删掉部分逗号、句尾加语气词。"""
    chars = list(text)
    n = len(chars)
    for _ in range(max(1, round(0.02 * n))):
        idx = [i for i, c in enumerate(chars) if c in CONFUSABLES]
        if not idx:
            break
        i = rng.choice(idx)
        chars[i] = rng.choice(CONFUSABLES[chars[i]])
    for _ in range(max(1, round(0.02 * n))):
        idx = [i for i, c in enumerate(chars) if "\u4e00" <= c <= "\u9fff"]
        if not idx:
            break
        del chars[rng.choice(idx)]
    chars = ["" if c == "，" and rng.random() < 0.15 else c for c in chars]
    out = "".join(chars)
    out = out.replace("。", "…", 1) if "。" in out and rng.random() < 0.5 else out
    sents = sentences(out)
    for _ in range(3):
        if not sents:
            break
        i = rng.randrange(len(sents))
        sents[i] = (rng.choice(FILLERS) + sents[i]) if rng.random() < 0.5 else (sents[i][:-1] + rng.choice(FILLERS) if sents[i].endswith("。") else sents[i] + rng.choice(FILLERS))
    return "".join(sents)


def homoglyph_attack(text: str, rng: random.Random) -> str:
    """人眼不可见的扰动：能换成 CJK 兼容区同形字的汉字全部替换，每 6–8 个字后插入一个零宽空格。"""
    table = homoglyph_map()
    out = []
    gap = 0
    for c in text:
        out.append(table.get(c, c))
        gap += 1
        if gap >= rng.randint(6, 8):
            out.append("\u200b")
            gap = 0
    return "".join(out)


def mix(base_text: str, other_text: str, frac: float, rng: random.Random) -> str:
    """把 base_text 中约 frac 比例的句子替换为 other_text 里的句子（保持位置）。"""
    base, other = sentences(base_text), sentences(other_text)
    if len(base) < 2 or not other:
        return base_text
    k = max(1, round(frac * len(base)))
    for i, j in enumerate(sorted(rng.sample(range(len(base)), k))):
        base[j] = other[i % len(other)]
    return "".join(base)


def _style_prompt(pairs: pd.DataFrame, row, rng: random.Random) -> list[dict]:
    same = pairs[(pairs.split == "train") & (pairs.domain == row.domain) & (pairs.qid != row.qid)]
    if len(same) < 2:
        same = pairs[pairs.split == "train"]
    ex = same.sample(2, random_state=rng.randrange(1 << 30))
    return [{"role": "user", "content": STYLE_TMPL.format(n=int(round(row.human_len / 50.0)) * 50, q=row.question,
                                                          q1=ex.iloc[0].question, a1=ex.iloc[0].human,
                                                          q2=ex.iloc[1].question, a2=ex.iloc[1].human)}]


def jobs_for(variant: str, pairs: pd.DataFrame, answers: pd.DataFrame) -> list[dict]:
    """构造某个手段在 test 集上的全部请求（只对主生成器的有效回答操作）。"""
    test = pairs[pairs.split == "test"]
    main = answers[(answers.generator == MAIN) & answers.ok].set_index("qid")
    model = REWRITERS[variant]
    jobs = []
    for row in test.itertuples():
        if row.qid not in main.index:
            continue
        text = main.loc[row.qid, "text"]
        if variant == "e1_para":
            req = {"messages": [{"role": "user", "content": f"{PARA}\n\n{text}"}]}
        elif variant in ("e2_deai", "e2_deai9b"):
            req = {"messages": [{"role": "user", "content": f"{DEAI}\n\n{text}"}]}
        elif variant == "e3_style":
            req = {"messages": _style_prompt(pairs, row, rng_for(row.qid, variant))}
        elif variant == "e6_roundtrip":
            req = {"messages": [{"role": "user", "content": f"{TO_EN}\n\n{text}"}]}
        else:
            raise ValueError(variant)
        req.update(model=model, temperature=0.8, max_tokens=6000 if model == config.FREE else 1500, enable_thinking=thinking_for(model))
        jobs.append({"key": row.qid, "request": req})
    return jobs


def valid(record: dict) -> bool:
    text = " ".join((record.get("content") or "").split())
    return bool(record.get("ok")) and record.get("finish_reason") == "stop" and len(text) >= 40


def _load(variant: str, key: str) -> dict:
    return json.loads((EVADE_DIR / variant / f"{key}.json").read_text(encoding="utf-8"))


def run(variant: str, concurrency: int = 4) -> None:
    pairs, answers = pd.read_csv(data_hc3.OUT), pd.read_csv(OUT / "ai_answers.csv")
    jobs = jobs_for(variant, pairs, answers)
    print(f"[{variant}] {len(jobs)} requests", flush=True)
    run_jobs(jobs, EVADE_DIR / variant, concurrency=concurrency)
    if variant == "e6_roundtrip":                       # 回译第二步：把第一步的英文译回中文，结果存为 <qid>_back
        follow = []
        for job in jobs:
            en = " ".join((_load(variant, job["key"]).get("content") or "").split())
            if len(en) >= 20:
                model = REWRITERS[variant]
                follow.append({"key": f"{job['key']}_back", "request": {"messages": [{"role": "user", "content": f"{TO_ZH}\n\n{en}"}],
                                                                         "model": model, "temperature": 0.8,
                                                                         "max_tokens": 6000 if model == config.FREE else 1500,
                                                                         "enable_thinking": thinking_for(model)}})
        print(f"[{variant}] {len(follow)} back-translation requests", flush=True)
        run_jobs(follow, EVADE_DIR / variant, concurrency=concurrency)
    else:
        follow = jobs
    retry = [{"key": job["key"] + "_retry", "request": job["request"]} for job in follow if not valid(_load(variant, job["key"]))]
    if retry:
        print(f"[{variant}] {len(retry)} retries", flush=True)
        run_jobs(retry, EVADE_DIR / variant, concurrency=concurrency)


def collect(variant: str) -> pd.DataFrame:
    """从原始返回整理某个手段的结果：qid, text, ok。"""
    folder = EVADE_DIR / variant
    rows = []
    for path in sorted(folder.glob("Q*.json")):
        if path.stem.endswith(("_retry", "_back")):
            continue
        qid = path.stem
        keys = [f"{qid}_back", f"{qid}_back_retry"] if variant == "e6_roundtrip" else [qid, f"{qid}_retry"]
        candidates = [json.loads((folder / f"{k}.json").read_text(encoding="utf-8")) for k in keys if (folder / f"{k}.json").exists()]
        if not candidates:
            continue
        good = next((c for c in candidates if valid(c)), None)
        final = good or candidates[-1]
        rows.append({"qid": qid, "variant": variant, "text": (final.get("content") or "").strip(), "ok": good is not None})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="“去 AI 味”规避手段的模型改写部分")
    parser.add_argument("--variant", default="all", choices=[*API_VARIANTS, "all"])
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--collect-only", action="store_true", help="不调用模型，只从已有原始返回整理 evade_api.csv")
    args = parser.parse_args()
    if not args.collect_only:
        for variant in (API_VARIANTS if args.variant == "all" else [args.variant]):
            run(variant, args.concurrency)
    frames = [collect(v) for v in API_VARIANTS if (EVADE_DIR / v).exists()]
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(OUT / "evade_api.csv", index=False, encoding="utf-8")
    print(table.groupby("variant").ok.agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
