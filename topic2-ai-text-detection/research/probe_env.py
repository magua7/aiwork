"""环境探测（不下载模型、不产生明显费用）：接口能力、可用模型、网络可达性。Key 只从本地 .env 读取，不打印。"""
import json
import os
import re
import sys
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings()
ENV = Path(r"D:\aatmp\aaaa\人工智能1\.env").read_text(encoding="utf-8")
KEY = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV, flags=re.M))["SILICONFLOW_API_KEY"].strip()
BASE = "https://api.siliconflow.cn/v1"
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
PROXY = {"http": os.environ.get("HTTP_PROXY", ""), "https": os.environ.get("HTTPS_PROXY", "")}


def chat(model, messages, **kw):
    body = {"model": model, "messages": messages, "max_tokens": 60, **kw}
    r = requests.post(f"{BASE}/chat/completions", headers=H, json=body, timeout=120)
    return r.status_code, r.text[:700]


print("=== models ===")
r = requests.get(f"{BASE}/models", headers=H, timeout=60)
ids = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
print(len(ids), "models")
print([i for i in ids if any(k in i.lower() for k in ("qwen", "glm", "embed", "bge", "llama", "deepseek", "0.5b", "0.6b", "1.5b", "1.7b", "4b", "8b", "9b"))][:80])

print("=== logprobs support (qwen 9b) ===")
code, text = chat("Qwen/Qwen3.5-9B", [{"role": "user", "content": "用一句话介绍长沙。"}], logprobs=True, top_logprobs=3, enable_thinking=False)
try:
    j = json.loads(text)
    ch = j["choices"][0]
    print("status", code, "finish", ch.get("finish_reason"), "logprobs present:", "logprobs" in ch, "content:", (ch["message"].get("content") or "")[:60])
    if ch.get("logprobs"):
        lp = ch["logprobs"]
        print("logprobs keys:", list(lp.keys()) if isinstance(lp, dict) else type(lp), "content sample:", str(lp.get("content"))[:300])
    print("usage:", j.get("usage"))
except Exception as e:
    print("status", code, "parse error", type(e).__name__, text[:300])

print("=== logit_bias / logprobs on 4B ===")
code, text = chat("Qwen/Qwen3.5-4B", [{"role": "user", "content": "用一句话介绍长沙。"}], logprobs=True, top_logprobs=5, enable_thinking=False)
print("status", code, text[:400])

print("=== embeddings ===")
for m in ("BAAI/bge-m3", "BAAI/bge-large-zh-v1.5", "Qwen/Qwen3-Embedding-0.6B"):
    try:
        r = requests.post(f"{BASE}/embeddings", headers=H, json={"model": m, "input": ["网络安全很重要"]}, timeout=60)
        j = r.json()
        dim = len(j["data"][0]["embedding"]) if r.status_code == 200 and j.get("data") else None
        print(m, "status", r.status_code, "dim", dim, "usage", j.get("usage"), "" if dim else r.text[:150])
    except Exception as e:
        print(m, "ERR", type(e).__name__, str(e)[:120])

print("=== free model check ===")
code, text = chat("THUDM/GLM-Z1-9B-0414", [{"role": "user", "content": "用一句话介绍长沙。"}], max_tokens=400)
print("status", code, text[:300])
