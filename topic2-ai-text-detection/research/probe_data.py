"""数据源可达性与体积探测：只发 HEAD 或很小的 GET，不下载大数据集。"""
import os

import requests
import urllib3

urllib3.disable_warnings()
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AI-Text-Detector-CourseBot/1.0 (course research)"}


def head(name, url, **kw):
    try:
        r = requests.head(url, headers=UA, timeout=25, allow_redirects=True, **kw)
        size = r.headers.get("Content-Length")
        if size and size.isdigit():
            print(f"{name}: {r.status_code} len={int(size) / 1e6:.2f} MB")
        else:
            print(f"{name}: {r.status_code} (no length) {r.headers.get('content-type', '')[:40]}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:100]}")


def get(name, url, n=600, **kw):
    try:
        r = requests.get(url, headers=UA, timeout=25, **kw)
        print(f"{name}: {r.status_code} bytes={len(r.content)} :: {r.text[:n]!r}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:100]}")


print("--- HuggingFace mirror ---")
head("hf-mirror HC3 chinese jsonl", "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3/resolve/main/hc3_chinese.jsonl")
head("hf-mirror HC3 english jsonl", "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3/resolve/main/hc3_english.jsonl")
head("hf-mirror Qwen2.5-0.5B-Instruct safetensors", "https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors")
head("hf-mirror Qwen2.5-0.5B safetensors", "https://hf-mirror.com/Qwen/Qwen2.5-0.5B/resolve/main/model.safetensors")
head("hf-mirror distilgpt2", "https://hf-mirror.com/distilbert/distilgpt2/resolve/main/model.safetensors")
head("hf-mirror TinyStories-33M", "https://hf-mirror.com/roneneldan/TinyStories-33M/resolve/main/model.safetensors")
get("hf-mirror HC3 file list", "https://hf-mirror.com/api/datasets/Hello-SimpleAI/HC3/tree/main", n=500)
get("hf-mirror range probe", "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3/resolve/main/hc3_chinese.jsonl", n=300,
    headers={**UA, "Range": "bytes=0-1023"})

print("--- HF datasets-server ---")
get("datasets-server rows", "https://datasets-server.huggingface.co/rows?dataset=Hello-SimpleAI/HC3&config=chinese&split=train&offset=0&length=2", n=300)
get("datasets-server (mirror host)", "https://datasets-server.hf-mirror.com/rows?dataset=Hello-SimpleAI/HC3&config=chinese&split=train&offset=0&length=2", n=300)

print("--- Wikipedia API ---")
get("zh.wikipedia robots", "https://zh.wikipedia.org/robots.txt", n=400)
get("zh.wikipedia api", "https://zh.wikipedia.org/w/api.php?action=query&list=random&rnnamespace=0&rnlimit=2&format=json", n=300)

print("--- GitHub ---")
get("github api", "https://api.github.com/repos/Hello-SimpleAI/ChatGPT-Detector", n=200)
head("gutenberg", "https://www.gutenberg.org/")
print("--- env proxy ---", os.environ.get("HTTPS_PROXY"))
