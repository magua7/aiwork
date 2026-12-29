"""小模型优先的混合抽取：正则基线负责召回候选，开源小模型只做"逐项判定 + 查漏"。

误差分析显示两类系统的错误正好互补：正则基线的误报大多是"词面相同、含义不同"（一词多义、语境不符），
而小模型（Qwen3.5-9B）独立完成整份抽取时召回率偏低。于是把任务拆成两段：
  1. 正则在全文上匹配出候选技能，并为每个候选取出命中词所在的上下文片段；
  2. 模型对每个候选回答"算不算这份 JD 的技能要求"，再从词表里补充规则漏掉的技能。
最终技能 = 保留的候选 ∪ 补充的技能。岗位类别、学历、经验三个字段沿用同一模型单次抽取（extract_llm）的结果。
与单次抽取相比，模型不需要"自己想起"词表里的每一项，只需要做逐项判断。
每次请求的原始返回同样落盘，可以断点续跑。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import extract_llm as xl
from src.taxonomy import Skill, Taxonomy, _ASCII_ONLY, load_taxonomy, normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
GOLD = ROOT / "data" / "annotations" / "gold.jsonl"
MAX_SNIPPETS = 3
CONTEXT_CHARS = 24
_SYMBOL = re.compile(r"[/+\-#.&|]")

SYSTEM_PROMPT = (
    "你是一名严谨的招聘信息审核员。只依据给出的 JD 原文作判断，不要用常识补充 JD 没有写到的内容。"
    "严格按照要求的格式输出，不要输出其他内容，也不要把思考过程写进输出。"
)

# 输出用"标签: 内容"的逐行文本而不是 JSON：小模型在 JSON 字符串里写理由时容易漏掉转义的引号、
# 或者把思考过程写进去导致输出被截断，逐行文本即使被截断也能解析出前面的部分。
OUTPUT_FORMAT = """输出格式（严格照下面的样子写三行，不要输出其他内容）：
保留: <算的候选，写序号或技能 id，用逗号分隔>
排除: <不算的候选，每项写成"序号或id(不超过12个字的理由)"，用分号分隔；都算就写"无">
补充: <规则没命中、但 JD 明确提到的技能 id，用逗号分隔；没有就写"无">
每个候选都必须出现在"保留"或"排除"里。"""
_LABEL = re.compile(r"(?:^|[\n{\"'“*])\s*(保留|排除|补充)\s*[:：]?")


def _flex(alias: str) -> re.Pattern:
    """与词表的匹配规则等价，但允许符号两侧出现空白，因而可以直接在未规范化的 JD 原文上定位命中位置。"""
    text = normalize(alias).strip().replace(" ", "\x00")
    if not _ASCII_ONLY.fullmatch(text.replace("\x00", " ")):
        return re.compile(re.escape(text).replace("\x00", r"\s+"), re.IGNORECASE)
    body = r"\s*[/+\-#.&|]\s*".join(re.escape(p).replace("\x00", r"\s+") for p in _SYMBOL.split(text))
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z])", re.IGNORECASE)


def evidence(skill: Skill, text: str, max_snippets: int = MAX_SNIPPETS) -> list[str]:
    """在 JD 原文上找出触发词的命中位置，返回最多 max_snippets 段带上下文的原文片段。"""
    spans = [(m.start(), m.end()) for alias in skill.aliases for m in _flex(alias).finditer(text)]
    spans += [(m.start(), m.end()) for pattern in skill.patterns for m in re.finditer(pattern, text, re.IGNORECASE)]
    snippets, taken = [], []
    for start, end in sorted(spans):                  # 紧挨着的重复命中只取一次
        if any(abs(start - s) < CONTEXT_CHARS for s in taken):
            continue
        left, right = max(0, start - CONTEXT_CHARS), min(len(text), end + CONTEXT_CHARS)
        snippet = re.sub(r"\s+", " ", text[left:right]).strip()
        snippets.append(("…" if left > 0 else "") + snippet + ("…" if right < len(text) else ""))
        taken.append(start)
        if len(snippets) >= max_snippets:
            break
    return snippets


def build_prompt(recruit_type: str, text: str, candidates: dict[str, list[str]], taxonomy: Taxonomy) -> str:
    lines = []
    for i, (sid, snippets) in enumerate(candidates.items(), start=1):
        skill = taxonomy.by_id[sid]
        shown = "；".join(f"({j}) {s}" for j, s in enumerate(snippets, 1)) or "（未定位到命中位置，请在原文中查找）"
        lines.append(f"{i}. {skill.id}：{skill.name}。命中片段：{shown}")
    return f"""下面是一份招聘岗位 JD，以及一组用关键词规则匹配出来的"候选技能"。规则只做字面匹配，候选里既有真有假。
请逐项判断每个候选算不算这份 JD 对求职者的技能要求，再从词表里补充规则漏掉的技能。

【判断标准】
- 岗位职责或任职要求里，把某项技能、工具、平台、知识领域或素质明确用到求职者身上的，算：
  "熟悉 / 了解 / 掌握 / 使用过 / 有……经验"算；只作为"加分项 / 优先条件"的也算；只在职责里出现、要求里没写的也算。
- 下面几种情况不算：
  1. 只出现在公司介绍、业务描述、福利待遇、办公环境里，与这个岗位要做的事无关；
  2. 只是在描述公司产品或系统本身，而不是在说求职者要具备的能力，例如"高可用的平台架构"里的"高可用"、"安全可靠的产品"里的"安全"；
  3. 根据岗位名称或行业惯例推测出来、JD 原文并没有写的；
  4. 词在原文里的意思和技能本身不同。

【技能词表】（"补充"只能从这里选）
{taxonomy.prompt_block()}

【候选技能】（每个候选最多列 {MAX_SNIPPETS} 处命中片段，按在原文中的出现顺序）
{chr(10).join(lines)}

{OUTPUT_FORMAT}

【招聘类型】{recruit_type}

【JD 原文】
{text[:xl.MAX_JD_CHARS]}"""


def _segments(content: str) -> dict[str, str]:
    """把输出切成"保留 / 排除 / 补充"三段；标签必须在行首（或引号之后），避免把理由里的同名词当成标签。"""
    out, marks = {}, list(_LABEL.finditer(content))
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(content)
        out.setdefault(mark.group(1), content[mark.end():end].strip().strip("`"))
    return out


def _ids_in(segment: str, taxonomy: Taxonomy, candidates: list[str]) -> tuple[list[str], list[str]]:
    """从一段输出里找出技能 id：候选的序号、技能 id、词表里的名称都认；词表外、像 id 的记为无效。"""
    found, invalid = [], []
    no_reason = re.sub(r"[（(][^（）()]*[）)]", "", segment)       # 括号里是理由，不参与序号识别
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_\-]*", no_reason):
        if token.lower() in taxonomy.by_id:
            found.append(token.lower())
        elif re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)+", token.lower()):
            invalid.append(token)
    for skill in taxonomy.skills:
        if skill.name.lower() in segment.lower() and skill.id not in found:
            found.append(skill.id)
    for number in re.findall(r"(?<![\w.])(\d{1,2})(?![\w.])", no_reason):
        index = int(number) - 1
        if 0 <= index < len(candidates) and candidates[index] not in found:
            found.append(candidates[index])
    return list(dict.fromkeys(found)), invalid


def parse(content: str, taxonomy: Taxonomy, candidates: list[str]) -> dict:
    """解析逐项判定的结果。没有被明确排除的候选一律保留，所以输出被截断时最多漏掉几条排除，不会丢掉整条结果。"""
    result = {"parse_ok": False, "keep": [], "add": [], "drop": {}, "invalid": [], "uncovered": []}
    if not content:
        return result
    segments = _segments(content)
    if not segments:                                   # 模型仍然输出了 JSON：按同样的三段处理
        obj = xl.extract_json(content)
        if not isinstance(obj, dict):
            return result
        keep, drop, add = obj.get("保留"), obj.get("排除"), obj.get("补充")
        segments = {"保留": " ".join(map(str, keep if isinstance(keep, list) else [keep])),
                    "排除": " ".join([*(map(str, drop.keys()) if isinstance(drop, dict) else map(str, drop or [])),
                                      *(f"{k}({v})" for k, v in drop.items())]) if drop else "",
                    "补充": " ".join(map(str, add if isinstance(add, list) else [add]))}
    listed, invalid_keep = _ids_in(segments.get("保留", ""), taxonomy, candidates)
    dropped, invalid_drop = _ids_in(segments.get("排除", ""), taxonomy, candidates)
    added, invalid_add = _ids_in(segments.get("补充", ""), taxonomy, candidates)
    keep = [sid for sid in listed if sid in candidates]
    drop = [sid for sid in dropped if sid in candidates]
    add = [sid for sid in added if sid not in candidates]
    if not (keep or drop or "保留" in segments or "排除" in segments):
        return result
    result["parse_ok"] = True
    reasons = {}
    excluded = segments.get("排除", "")
    pairs = re.findall(r"([A-Za-z0-9_\-]+)\s*[（(]([^（）()]*)[）)]", excluded)          # 逐行格式：id(理由)
    pairs += re.findall(r'([A-Za-z0-9_\-]+)"?\s*[:：]\s*"([^"]*)"', excluded)           # JSON 格式："id": "理由"
    for token, reason in pairs:
        sid = token if token in candidates else candidates[int(token) - 1] if token.isdigit() and 0 <= int(token) - 1 < len(candidates) else None
        if sid in drop and sid not in reasons:
            reasons[sid] = reason.strip()[:60]
    result["drop"] = reasons
    result["keep"] = [sid for sid in candidates if sid not in drop]
    result["add"] = [sid for sid in add if sid not in candidates]
    result["invalid"] = invalid_keep + invalid_drop + invalid_add
    result["uncovered"] = [sid for sid in candidates if sid not in keep and sid not in drop]
    return result


def run(df: pd.DataFrame, client: xl.LLMClient, out_dir: Path, taxonomy: Taxonomy, class_from: pd.DataFrame,
        concurrency: int = 4) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = class_from.set_index("jd_id")
    todo = df
    jobs = [(row, out_dir / f"{row.jd_id}.json") for _, row in todo.iterrows()
            if not (out_dir / f"{row.jd_id}.json").exists()]   # 已有结果的跳过，可断点续跑

    def work(row, path):
        candidates = {sid: evidence(taxonomy.by_id[sid], row["text"]) for sid in taxonomy.match(row["text"])}
        prompt = build_prompt(row["recruit_type"], row["text"], candidates, taxonomy)
        started = time.time()
        outcome = client.chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
        record = {"jd_id": row["jd_id"], "model": client.model, "latency_s": round(time.time() - started, 2),
                  "prompt_chars": len(prompt), "candidates": list(candidates)}
        if outcome["ok"]:
            resp = outcome["response"]
            message = ((resp.get("choices") or [{}])[0].get("message") or {})
            record.update({"content": message.get("content"), "reasoning_chars": len(message.get("reasoning_content") or ""),
                           "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"),
                           "served_model": resp.get("model"), "usage": resp.get("usage"), "ok": True})
        else:
            record.update({"ok": False, "error": outcome.get("error")})
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, row, path) for row, path in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} done", flush=True)

    rows = []
    for _, row in todo.iterrows():
        rec = json.loads((out_dir / f"{row.jd_id}.json").read_text(encoding="utf-8"))
        candidates = list(rec.get("candidates") or [])
        parsed = parse(rec.get("content") or "", taxonomy, candidates)
        usage = rec.get("usage") or {}
        keep = candidates if not parsed["parse_ok"] else parsed["keep"]     # 解析失败时退回正则结果
        base = classes.loc[row["jd_id"]] if row["jd_id"] in classes.index else None
        rows.append({"jd_id": row["jd_id"],
                     "role": base["role"] if base is not None else None,
                     "education": base["education"] if base is not None else None,
                     "exp_class": base["exp_class"] if base is not None else None,
                     "skills": ";".join(sorted(set(keep) | set(parsed["add"]))),
                     "skills_keep_only": ";".join(sorted(keep)),
                     "parse_ok": parsed["parse_ok"], "invalid_skills": ";".join(sorted(set(parsed["invalid"]))),
                     "n_candidates": len(candidates), "n_keep": len(keep),
                     "n_drop": len(parsed["drop"]), "n_add": len(parsed["add"]), "n_uncovered": len(parsed["uncovered"]),
                     "drop_reasons": json.dumps(parsed["drop"], ensure_ascii=False),
                     "ok": rec.get("ok"), "error": rec.get("error"), "finish_reason": rec.get("finish_reason"),
                     "latency_s": rec.get("latency_s"), "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens"),
                     "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="正则召回候选 + 开源模型逐项判定的混合抽取")
    parser.add_argument("--run-tag", required=True, help="本次运行的名字，用作输出子目录")
    parser.add_argument("--model", default=None, help="默认取 .env 的 SILICONFLOW_MODEL，例如 Qwen/Qwen3.5-9B")
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容接口，默认取 .env")
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--class-from", default=None, help="岗位类别、学历、经验三个字段沿用哪次单次抽取的结果（运行标签）")
    parser.add_argument("--test-set", action="store_true", help="只跑标注测试集里的 JD（默认跑全部语料）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（调试用）")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1600, help="输出上限；每个候选要写一句排除理由，比单次抽取长")
    args = parser.parse_args()

    env = {**xl.load_env(ROOT / ".env"), **os.environ}
    base_url = args.base_url or env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    api_key = env.get(args.api_key_env, "")
    model = args.model or env.get("SILICONFLOW_MODEL")

    df = pd.read_csv(ROOT / "data" / "processed" / "jd_clean.csv")
    if args.test_set:
        keep = {json.loads(line)["jd_id"] for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()}
        df = df[df.jd_id.isin(keep)]
    df = df.head(args.limit) if args.limit else df
    class_from = pd.read_csv(OUT / f"llm_pred_{args.class_from}.csv") if args.class_from else pd.DataFrame(columns=["jd_id"])
    taxonomy = load_taxonomy()
    out_dir = OUT / "llm_raw" / args.run_tag
    pending = [jid for jid in df.jd_id if not (out_dir / f"{jid}.json").exists()]
    if pending and not api_key and "siliconflow" in base_url:      # 全部原始返回都已保存时，不需要 Key 也能重新解析
        raise SystemExit(f"没有找到 API Key：请在 .env 或环境变量 {args.api_key_env} 中设置（还有 {len(pending)} 条 JD 没有模型返回）")
    client = xl.LLMClient(base_url, api_key, model, temperature=args.temperature, max_tokens=args.max_tokens, enable_thinking=False)
    pred = run(df, client, out_dir, taxonomy, class_from, concurrency=args.concurrency)

    def count(column) -> float:
        return round(float(pred[column].str.split(";").map(lambda xs: len([x for x in xs if x])).mean()), 2)

    summary_path = OUT / f"llm_run_{args.run_tag}.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if pending:
        ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:                                   # 只是用已保存的原始返回重新解析：沿用原来的运行时间和模型名
        ran_at = previous.get("ran_at_utc", "")
        if len(df):
            model = model or json.loads((out_dir / f"{df.jd_id.iloc[0]}.json").read_text(encoding="utf-8")).get("model")
    summary = {
        "run_tag": args.run_tag, "model": model, "base_url": base_url, "ran_at_utc": ran_at,
        "params": {"strategy": "regex_candidates_judge", "temperature": args.temperature, "thinking": False,
                   "with_hints": True, "max_tokens": client.max_tokens, "concurrency": args.concurrency,
                   "class_from": args.class_from, "test_set_only": args.test_set},
        "jds": int(len(pred)), "api_ok": int(pred.ok.sum()), "parse_ok": int(pred.parse_ok.sum()),
        "jds_with_invalid_skills": int((pred.invalid_skills != "").sum()),
        "jds_with_uncovered_candidates": int((pred.n_uncovered > 0).sum()),
        "candidates_per_jd_mean": round(float(pred.n_candidates.mean()), 2),
        "kept_per_jd_mean": round(float(pred.n_keep.mean()), 2), "dropped_per_jd_mean": round(float(pred.n_drop.mean()), 2),
        "added_per_jd_mean": round(float(pred.n_add.mean()), 2),
        "skills_per_jd_mean": count("skills"),
        "prompt_tokens_total": int(pred.prompt_tokens.fillna(0).sum()), "completion_tokens_total": int(pred.completion_tokens.fillna(0).sum()),
        "reasoning_tokens_total": int(pred.reasoning_tokens.fillna(0).sum()),
        "latency_s_mean": round(float(pred.latency_s.mean()), 2),
    }
    for name, column in ((args.run_tag, "skills"), (f"{args.run_tag}_keeponly", "skills_keep_only")):
        out = pred.drop(columns=[c for c in ("skills", "skills_keep_only") if c != column]).rename(columns={column: "skills"})
        out.to_csv(OUT / f"llm_pred_{name}.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    (summary_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
