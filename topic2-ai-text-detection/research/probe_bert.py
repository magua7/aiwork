"""探测：BERT-tiny 中文预训练模型在镜像上的文件与体积（只读取响应头和前几个字节，不下载模型）。"""
import os
import sys

import requests

from src.llm import UA

BASE = "https://hf-mirror.com/ckiplab/bert-tiny-chinese/resolve/main/"
proxies = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY") if os.environ.get(k)}
for name in ("config.json", "vocab.txt", "tokenizer_config.json", "pytorch_model.bin", "model.safetensors"):
    r = requests.get(BASE + name, headers={"User-Agent": UA, "Range": "bytes=0-0"}, proxies=proxies, timeout=60, stream=True)
    size = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length")
    print(name, r.status_code, "bytes:", size, "final_host:", requests.utils.urlparse(r.url).netloc, flush=True)
    r.close()
r = requests.get(BASE + "config.json", headers={"User-Agent": UA}, proxies=proxies, timeout=60)
sys.stdout.buffer.write(r.content[:1500])
