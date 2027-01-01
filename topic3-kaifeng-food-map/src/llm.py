"""OpenAI 兼容接口的轻量客户端：对话、向量化、重排、文生图。
Key 只在 .env / 环境变量里；每次请求的原始返回落盘，支持断点续跑；4xx（除 429）不重试。"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from . import config

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Hometown-Food-Map-CourseBot/1.0 (course project; GitHub magua7)"
DEFAULT_BASE = "https://api.siliconflow.cn/v1"


def load_env(path: Path = config.ROOT / ".env") -> dict[str, str]:
    if not path.exists():
        return {}
    return dict(re.findall(r"^([A-Z_]+)=(.*)$", path.read_text(encoding="utf-8"), flags=re.M))


class Client:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key_env: str = "SILICONFLOW_API_KEY",
                 temperature: float = 0.3, max_tokens: int = 2048, timeout: int = 300, max_retries: int = 5) -> None:
        env = {**load_env(), **os.environ}
        self.base_url = (base_url or env.get("SILICONFLOW_BASE_URL") or DEFAULT_BASE).rstrip("/")
        self.api_key = env.get(api_key_env, "")
        self.model = model or config.LLM
        self.temperature, self.max_tokens, self.timeout, self.max_retries = temperature, max_tokens, timeout, max_retries
        self._lock = threading.Lock()
        self.calls = 0

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": UA}

    def _post(self, path: str, body: dict) -> dict:
        if not self.api_key:
            raise RuntimeError("没有找到 API Key：请在 .env 中设置 SILICONFLOW_API_KEY")
        delay, error = 2.0, ""
        for _ in range(self.max_retries):
            try:
                with self._lock:
                    self.calls += 1
                resp = requests.post(f"{self.base_url}{path}", headers=self.headers, json=body, timeout=self.timeout)
                if resp.status_code == 200:
                    return {"ok": True, "response": resp.json()}
                error = f"HTTP {resp.status_code} {resp.text[:160]}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    break
            except requests.RequestException as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(delay)
            delay = min(60, delay * 2)
        return {"ok": False, "error": error}

    def chat(self, messages: list[dict], model: str | None = None, temperature: float | None = None,
             max_tokens: int | None = None, **extra) -> dict:
        """一次对话。返回记录带 content、reasoning、finish_reason、usage、latency_s。"""
        body = {"model": model or self.model, "messages": messages,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens if max_tokens is None else max_tokens, **extra}
        started = time.time()
        outcome = self._post("/chat/completions", body)
        record = {"model": body["model"], "temperature": body["temperature"], "latency_s": round(time.time() - started, 2)}
        if not outcome["ok"]:
            return {**record, "ok": False, "error": outcome["error"]}
        choice = (outcome["response"].get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = outcome["response"].get("usage") or {}
        return {**record, "ok": True, "content": message.get("content") or "", "reasoning": message.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"), "served_model": outcome["response"].get("model")}

    def embed(self, texts: list[str], model: str = config.EMBED_MODEL, batch: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch):
            outcome = self._post("/embeddings", {"model": model, "input": texts[start:start + batch]})
            if not outcome["ok"]:
                raise RuntimeError(f"向量化失败：{outcome['error']}")
            vectors.extend(item["embedding"] for item in outcome["response"]["data"])
        return vectors

    def rerank(self, query: str, documents: list[str], model: str = config.RERANK_MODEL, top_n: int | None = None) -> list[dict]:
        outcome = self._post("/rerank", {"model": model, "query": query, "documents": documents, "top_n": top_n or len(documents)})
        if not outcome["ok"]:
            raise RuntimeError(f"重排失败：{outcome['error']}")
        return outcome["response"]["results"]

    def image(self, prompt: str, negative_prompt: str = "", seed: int | None = None, image_size: str = "1024x1024") -> dict:
        body = {"model": config.IMAGE_MODEL, "prompt": prompt, "negative_prompt": negative_prompt, "image_size": image_size, "batch_size": 1}
        if seed is not None:
            body["seed"] = seed
        started = time.time()
        outcome = self._post("/images/generations", body)
        if not outcome["ok"]:
            return {"ok": False, "error": outcome["error"]}
        return {"ok": True, "latency_s": round(time.time() - started, 2), "images": outcome["response"].get("images"), "seed": outcome["response"].get("seed")}


def extract_json(text: str) -> dict | list | None:
    """从模型输出里取出最外层的 JSON 对象 / 数组（容忍 ```json 围栏与前后闲话）；失败返回 None。"""
    text = re.sub(r"```(?:json)?", "", text)
    for start in [i for i, ch in enumerate(text) if ch in "{["]:
        opener = text[start]
        closer = "}" if opener == "{" else "]"
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    return None


def run_jobs(jobs: list[dict], out_dir: Path, concurrency: int = 4) -> list[dict]:
    """批量执行对话请求；每个请求的原始返回保存在 out_dir/<key>.json，已存在的跳过（断点续跑）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [job for job in jobs if not (out_dir / f"{job['key']}.json").exists()]
    client = Client()

    def work(job):
        record = {"key": job["key"], **client.chat(**job["request"])}
        (out_dir / f"{job['key']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, job) for job in todo]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 50 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} done", flush=True)
    return [json.loads((out_dir / f"{job['key']}.json").read_text(encoding="utf-8")) for job in jobs]
