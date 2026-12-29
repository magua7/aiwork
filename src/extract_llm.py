"""用开源大模型抽取 JD 信息（经 OpenAI 兼容接口）。

同一套代码既可以调用云端部署的开源模型（默认：硅基流动 Qwen/Qwen3.5-27B），
也可以指向本地 llama.cpp 的 llama-server（OpenAI 兼容），便于在有显卡的机器上复现。

抽取四项：岗位类别、学历要求、经验要求类别、技能（限定在技能词表内）。
每次请求的原始返回都落盘，解析失败、词表外的技能等都会被记录，供误差分析使用。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.taxonomy import Taxonomy, load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
ROLES = ["安全攻防研究", "安全研发", "安全运营服务", "安全管理合规", "网络工程", "运维/技术支持", "其他"]
EXP_CLASSES = ["不限", "应届/在校", "1-3年", "3-5年", "5年以上", "未提及"]
EDU_CLASSES = ["不限", "大专", "本科", "硕士", "博士", "未提及"]
MAX_JD_CHARS = 3000

SYSTEM_PROMPT = (
    "你是一名严谨的招聘信息抽取器。只依据给出的 JD 原文作答，不要用常识补充 JD 没有写到的内容。"
    "只输出一个 JSON 对象，不要输出任何解释。"
)

ROLE_DEFINITIONS = """【岗位类别】七选一
- 安全攻防研究：渗透测试、攻防对抗、红队、漏洞挖掘与研究、逆向与二进制分析、恶意样本分析
- 安全研发：安全产品/安全系统/安全平台的开发，代码审计，数据安全技术，密码与隐私计算，终端安全，AI/大模型安全的研发岗
- 安全运营服务：安全运营与监控告警处置、应急响应、安全服务/驻场、安全产品的技术支持与交付
- 安全管理合规：安全合规、体系与制度建设、审计、风险评估、等保测评、安全咨询与售前解决方案
- 网络工程：网络工程师、网络规划/建设/运维、数通、无线网络、网络研发
- 运维/技术支持：系统运维、IT 运维、云平台/算力运维、DevOps/SRE、实施与技术支持（非安全产品）
- 其他：以上都不是"""

EXP_DEFINITIONS = """【经验要求类别】六选一，取对求职者的最低硬性要求
- 不限：明确写了经验不限、无经验要求
- 应届/在校：面向应届毕业生、在校生或实习生；或属于校招/实习岗位且没有写年限要求
- 1-3年 / 3-5年 / 5年以上：JD 写了"N年以上"或"N-M年"，按 N 归类（N≤2 记 1-3年，N 为 3~4 记 3-5年，N≥5 记 5年以上）
- 未提及：以上情况都没有
注意："有 N 年经验者优先""有实习经验优先"属于加分项而不是硬性要求，不要据此归入年限类别。"""

EDU_DEFINITIONS = """【学历要求】六选一，取 JD 明确要求的最低学历
- 不限 / 大专（含"专科"）/ 本科 / 硕士（含"研究生"）/ 博士；JD 没有写学历要求时记"未提及"
- 同时写了多个学历时取最低的，例如"本科及以上，硕士优先"记"本科"，"大专及以上"记"大专"。"""


RECALL_NOTE = """【完整性要求】输出前逐句核对 JD 原文和技能清单：凡是 JD 在职责、要求或加分项里写到的技能都要选，
包括只出现一次的工具名、协议名、产品名，以及明确写出的通用素质（如沟通能力、学习能力、抗压）。
宁全勿漏；但仍然不要选 JD 没有写到的技能。"""


def build_prompt(recruit_type: str, text: str, taxonomy: Taxonomy, with_hints: bool = True,
                 recall_mode: bool = False) -> str:
    skill_block = taxonomy.prompt_block() if with_hints else "\n".join(
        f"{s.id}：{s.name}" for s in taxonomy.skills
    )
    return f"""下面是一份招聘岗位 JD，请抽取四项信息并输出 JSON。

{ROLE_DEFINITIONS}

{EDU_DEFINITIONS}

{EXP_DEFINITIONS}

【技能】从下面的技能词表中，选出 JD 明确提到的技能，输出技能 id：
- 任职要求或岗位职责里出现的技能都算；只出现在公司介绍、福利、办公环境里的不算。
- "熟悉""了解""掌握""用过"都算提到；仅作为"加分项/优先"的也算提到。
- JD 没有提到的不要选；不要根据岗位名称或行业惯例推测。词表里没有对应项的技能不要硬凑。
{RECALL_NOTE if recall_mode else ""}
{skill_block}

输出格式（只要这个 JSON 对象）：
{{"岗位类别": "...", "学历要求": "...", "经验要求": "...", "技能": ["id1", "id2"]}}

【招聘类型】{recruit_type}

【JD 原文】
{text[:MAX_JD_CHARS]}"""


def load_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return dict(re.findall(r"^([A-Z_]+)=(.*)$", path.read_text(encoding="utf-8"), flags=re.M))


def extract_json(content: str) -> dict | None:
    """容忍 ```json 围栏、前后多余文字、尾逗号等常见格式问题。"""
    content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M | re.I).strip()
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None
    body = content[start:end + 1]
    for candidate in (body, re.sub(r",\s*([}\]])", r"\1", body)):
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def _to_exp_class(years: int) -> str:
    return "不限" if years <= 0 else "1-3年" if years <= 2 else "3-5年" if years <= 4 else "5年以上"


def normalize_class(field: str, value) -> str | None:
    """把模型输出的类别字符串归一到有限选项；完全对不上的返回 None（计入类别错误）。"""
    if not isinstance(value, str):
        return None
    text = re.sub(r"\s+", "", value.strip())      # "3-5 年" 与 "3-5年" 视为相同
    classes = {"role": ROLES, "education": EDU_CLASSES, "exp_class": EXP_CLASSES}[field]
    for cls in classes:
        if cls in text:
            return cls
    if field == "exp_class":
        if re.search(r"应届|在校|实习", text):
            return "应届/在校"
        if "不限" in text:
            return "不限"
        m = re.search(r"(\d+)\s*年", text)
        if m:
            return _to_exp_class(int(m.group(1)))
    if field == "education":
        for word, cls in (("专科", "大专"), ("研究生", "硕士"), ("学士", "本科")):
            if word in text:
                return cls
    return None


def parse_output(content: str, taxonomy: Taxonomy) -> dict:
    """把模型返回解析成规范字段；记录格式是否合法、有多少技能不在词表内。"""
    obj = extract_json(content)
    result = {"parse_ok": obj is not None, "role": None, "education": None, "exp_class": None,
              "skills": [], "invalid_skills": [], "raw_classes": {}}
    if obj is None:
        return result
    result["role"] = normalize_class("role", obj.get("岗位类别"))
    result["education"] = normalize_class("education", obj.get("学历要求"))
    result["exp_class"] = normalize_class("exp_class", obj.get("经验要求"))
    result["raw_classes"] = {k: obj.get(k) for k in ("岗位类别", "学历要求", "经验要求")}
    name_to_id = {s.name.lower(): s.id for s in taxonomy.skills}
    raw_skills = obj.get("技能") or []
    if isinstance(raw_skills, str):
        raw_skills = [x for x in re.split(r"[;，,、\s]+", raw_skills) if x]
    for item in raw_skills if isinstance(raw_skills, list) else []:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item in taxonomy.by_id:
            result["skills"].append(item)
        elif item.lower() in name_to_id:
            result["skills"].append(name_to_id[item.lower()])
        else:
            result["invalid_skills"].append(item)
    result["skills"] = sorted(set(result["skills"]))
    return result


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0,
                 max_tokens: int = 800, enable_thinking: bool = False, thinking_budget: int | None = None,
                 structured: bool = False, timeout: int = 120, max_retries: int = 6) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.enable_thinking, self.thinking_budget, self.structured = enable_thinking, thinking_budget, structured
        self.timeout, self.max_retries = timeout, max_retries
        self._lock = threading.Lock()
        self.calls = 0

    def chat(self, messages: list[dict], schema: dict | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens}
        if self.enable_thinking is not None:          # None：请求体不带该字段（部分本地推理服务不认识）
            body["enable_thinking"] = self.enable_thinking
            if self.enable_thinking and self.thinking_budget:
                body["thinking_budget"] = self.thinking_budget
        if self.structured and schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "jd_extraction", "schema": schema}}
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(self.url, headers=self.headers, json=body, timeout=self.timeout)
                with self._lock:
                    self.calls += 1
                if resp.status_code == 200:
                    return {"ok": True, "response": resp.json()}
                if resp.status_code == 400:
                    return {"ok": False, "error": f"HTTP 400 {resp.text[:200]}"}
                error = f"HTTP {resp.status_code} {resp.text[:120]}"
            except requests.RequestException as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(delay)
            delay = min(60, delay * 2)
        return {"ok": False, "error": error}


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "岗位类别": {"type": "string", "enum": ROLES},
        "学历要求": {"type": "string", "enum": EDU_CLASSES},
        "经验要求": {"type": "string", "enum": EXP_CLASSES},
        "技能": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["岗位类别", "学历要求", "经验要求", "技能"],
    "additionalProperties": False,
}


def run(df: pd.DataFrame, client: LLMClient, out_dir: Path, taxonomy: Taxonomy, with_hints: bool = True,
        concurrency: int = 4, limit: int | None = None, recall_mode: bool = False) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = df if limit is None else df.head(limit)
    jobs = [(row, out_dir / f"{row.jd_id}.json") for _, row in todo.iterrows()
            if not (out_dir / f"{row.jd_id}.json").exists()]   # 已有结果的跳过，可断点续跑

    def work(row, path):
        prompt = build_prompt(row["recruit_type"], row["text"], taxonomy, with_hints, recall_mode)
        started = time.time()
        outcome = client.chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                              schema=OUTPUT_SCHEMA if client.structured else None)
        record = {"jd_id": row["jd_id"], "model": client.model, "latency_s": round(time.time() - started, 2),
                  "prompt_chars": len(prompt)}
        if outcome["ok"]:
            resp = outcome["response"]
            choice = (resp.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            record.update({"content": message.get("content"), "reasoning_chars": len(message.get("reasoning_content") or ""),
                           "finish_reason": choice.get("finish_reason"), "served_model": resp.get("model"),
                           "usage": resp.get("usage"), "ok": True})
        else:
            record.update({"ok": False, "error": outcome.get("error")})
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, row, path) for row, path in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} done", flush=True)

    rows = []
    for _, row in todo.iterrows():
        rec = json.loads((out_dir / f"{row.jd_id}.json").read_text(encoding="utf-8"))
        parsed = parse_output(rec.get("content") or "", taxonomy)
        usage = rec.get("usage") or {}
        rows.append({"jd_id": row["jd_id"], **parsed, "ok": rec.get("ok"), "error": rec.get("error"),
                     "finish_reason": rec.get("finish_reason"), "latency_s": rec.get("latency_s"),
                     "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                     "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")})
    pred = pd.DataFrame(rows)
    pred["skills"] = pred["skills"].map(lambda xs: ";".join(xs))
    pred["invalid_skills"] = pred["invalid_skills"].map(lambda xs: ";".join(xs))
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="开源大模型 JD 抽取")
    parser.add_argument("--run-tag", required=True, help="本次运行的名字，用作输出子目录")
    parser.add_argument("--model", default=None, help="默认取 .env 的 SILICONFLOW_MODEL")
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容接口，默认取 .env；本地 llama-server 可填 http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY", help="存放 Key 的环境变量名（也可写在 .env）")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "jd_clean.csv"))
    parser.add_argument("--ids", default=None, help="只跑这些 jd_id，逗号分隔（开发集调试用）")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-hints", action="store_true", help="提示词里技能清单只给名称，不给触发词示例")
    parser.add_argument("--thinking", action="store_true", help="开启思考模式（慢且更贵）")
    parser.add_argument("--thinking-budget", type=int, default=2048)
    parser.add_argument("--structured", action="store_true", help="使用 json_schema 结构化输出")
    parser.add_argument("--recall", action="store_true", help="在提示词里加入完整性要求（宁全勿漏），用于对照")
    parser.add_argument("--no-enable-thinking-param", action="store_true",
                        help="请求体不带 enable_thinking（部分本地推理服务不认识该参数）")
    args = parser.parse_args()

    env = {**load_env(ROOT / ".env"), **os.environ}
    base_url = args.base_url or env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    api_key = env.get(args.api_key_env, "")
    model = args.model or env.get("SILICONFLOW_MODEL")
    df = pd.read_csv(args.data)
    if args.ids:
        df = df[df.jd_id.isin(args.ids.split(","))]
    out_dir = ROOT / "data" / "outputs" / "llm_raw" / args.run_tag
    taxonomy = load_taxonomy()
    pending = [jid for jid in df.jd_id if not (out_dir / f"{jid}.json").exists()]
    if pending and not api_key and "siliconflow" in base_url:      # 全部原始返回都已保存时，不需要 Key 也能重新解析
        raise SystemExit(f"没有找到 API Key：请在 .env 或环境变量 {args.api_key_env} 中设置（还有 {len(pending)} 条 JD 没有模型返回）")
    client = LLMClient(base_url, api_key, model, temperature=args.temperature,
                       enable_thinking=None if args.no_enable_thinking_param else args.thinking,
                       thinking_budget=args.thinking_budget if args.thinking else None, structured=args.structured)
    pred = run(df, client, out_dir, taxonomy, with_hints=not args.no_hints, concurrency=args.concurrency,
               recall_mode=args.recall)

    summary_path = ROOT / "data" / "outputs" / f"llm_run_{args.run_tag}.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if pending:
        ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:                                   # 只是用已保存的原始返回重新解析：沿用原来的运行时间和模型名
        ran_at = previous.get("ran_at_utc", "")
        if len(df):
            model = model or json.loads((out_dir / f"{df.jd_id.iloc[0]}.json").read_text(encoding="utf-8")).get("model")
    summary = {
        "run_tag": args.run_tag, "model": model, "base_url": base_url, "ran_at_utc": ran_at,
        "params": {"temperature": args.temperature, "thinking": args.thinking, "thinking_budget": args.thinking_budget if args.thinking else None,
                   "structured": args.structured, "with_hints": not args.no_hints, "recall_mode": args.recall,
                   "max_tokens": client.max_tokens, "concurrency": args.concurrency},
        "jds": int(len(pred)), "api_ok": int(pred.ok.sum()), "parse_ok": int(pred.parse_ok.sum()),
        "jds_with_invalid_skills": int((pred.invalid_skills != "").sum()),
        "skills_per_jd_mean": round(float(pred.skills.str.split(";").map(lambda xs: len([x for x in xs if x])).mean()), 2),
        "prompt_tokens_total": int(pred.prompt_tokens.fillna(0).sum()), "completion_tokens_total": int(pred.completion_tokens.fillna(0).sum()),
        "reasoning_tokens_total": int(pred.reasoning_tokens.fillna(0).sum()),
        "latency_s_mean": round(float(pred.latency_s.mean()), 2),
    }
    pred.to_csv(ROOT / "data" / "outputs" / f"llm_pred_{args.run_tag}.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
