"""OpenAI 兼容接口的轻量客户端（对话、向量化）。

实验里所有需要调用模型的地方都经过这里：统一读取 Key（只在 .env 或环境变量里，不进代码、不进仓库）、
统一的 User-Agent、失败退避重试，并且每次请求的原始返回都落盘，支持断点续跑——
评测、统计和图表都可以在不再调用模型的情况下离线复现。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AI-Text-Detector-CourseBot/1.0 (course research; GitHub magua7)"
DEFAULT_BASE = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"


def load_env(path: Path = ROOT / ".env") -> dict[str, str]:
    if not path.exists():
        return {}
    return dict(re.findall(r"^([A-Z_]+)=(.*)$", path.read_text(encoding="utf-8"), flags=re.M))


class Client:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key_env: str = "SILICONFLOW_API_KEY",
                 temperature: float = 0.7, max_tokens: int = 1024, enable_thinking: bool = False, timeout: int = 180,
                 max_retries: int = 6) -> None:
        env = {**load_env(), **os.environ}
        self.base_url = (base_url or env.get("SILICONFLOW_BASE_URL") or DEFAULT_BASE).rstrip("/")
        self.api_key = env.get(api_key_env, "")
        self.model = model or env.get("SILICONFLOW_MODEL")
        self.temperature, self.max_tokens = temperature, max_tokens
        self.enable_thinking, self.timeout, self.max_retries = enable_thinking, timeout, max_retries
        self._lock = threading.Lock()
        self.calls = 0

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": UA}

    def _post(self, path: str, body: dict) -> dict:
        if not self.api_key:
            raise RuntimeError("没有找到 API Key：请在 .env 中设置 SILICONFLOW_API_KEY")
        delay = 2.0
        error = ""
        for _ in range(self.max_retries):
            try:
                with self._lock:
                    self.calls += 1
                resp = requests.post(f"{self.base_url}{path}", headers=self.headers, json=body, timeout=self.timeout)
                if resp.status_code == 200:
                    return {"ok": True, "response": resp.json()}
                error = f"HTTP {resp.status_code} {resp.text[:160]}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:   # 请求本身有误或账户问题，重试没有意义
                    break
            except requests.RequestException as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(delay)
            delay = min(60, delay * 2)
        return {"ok": False, "error": error}

    def chat(self, messages: list[dict], model: str | None = None, temperature: float | None = None,
             max_tokens: int | None = None, enable_thinking: bool | None = None, **extra) -> dict:
        """一次对话。返回记录里带 content、reasoning、finish_reason、usage、latency_s。

        enable_thinking=None 表示请求里不带这个字段（非 Qwen3 系列的模型不认识它）。
        """
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        body = {"model": model or self.model, "messages": messages,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens if max_tokens is None else max_tokens, **extra}
        if thinking is not None:
            body["enable_thinking"] = thinking
        started = time.time()
        outcome = self._post("/chat/completions", body)
        record = {"model": body["model"], "latency_s": round(time.time() - started, 2)}
        if not outcome["ok"]:
            return {**record, "ok": False, "error": outcome["error"]}
        choice = (outcome["response"].get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = outcome["response"].get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return {**record, "ok": True, "content": message.get("content") or "", "reasoning": message.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"), "reasoning_tokens": details.get("reasoning_tokens", 0),
                "served_model": outcome["response"].get("model")}

    def embed(self, texts: list[str], model: str = EMBED_MODEL, batch: int = 32) -> list[list[float]]:
        """文本向量。按 batch 条一批调用，返回与输入等长的向量列表。"""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch):
            outcome = self._post("/embeddings", {"model": model, "input": texts[start:start + batch]})
            if not outcome["ok"]:
                raise RuntimeError(f"向量化失败：{outcome['error']}")
            vectors.extend(item["embedding"] for item in outcome["response"]["data"])
        return vectors


def run_jobs(jobs: list[dict], out_dir: Path, concurrency: int = 4) -> list[dict]:
    """批量执行对话请求；每个请求的原始返回保存在 out_dir/<key>.json，已存在的跳过（断点续跑）。

    job 是 {"key": 唯一标识, "request": {"messages": [...], 其余为 chat() 的关键字参数}}，返回按 jobs 的顺序。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [job for job in jobs if not (out_dir / f"{job['key']}.json").exists()]
    client = Client()

    def work(job):
        request = job["request"]
        record = {"key": job["key"], **client.chat(**request)}
        (out_dir / f"{job['key']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, job) for job in todo]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 50 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} done", flush=True)
    return [json.loads((out_dir / f"{job['key']}.json").read_text(encoding="utf-8")) for job in jobs]
