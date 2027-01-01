"""辅助：回译第二步（英→中）提前做。evade.py 的 e6_roundtrip 要等第一步全部完成才开始第二步；
这里对已经拿到英文译文的题立即发起回译，结果写到同一目录的 <qid>_back.json，主进程之后会自动跳过。"""
import json
import sys
import time

import pandas as pd

from src import config
from src.evade import EVADE_DIR, TO_ZH
from src.llm import run_jobs

folder = EVADE_DIR / "e6_roundtrip"
for _ in range(60):
    jobs = []
    for path in sorted(folder.glob("Q*.json")):
        if path.stem.endswith(("_back", "_retry")):
            continue
        if (folder / f"{path.stem}_back.json").exists():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        en = " ".join((rec.get("content") or "").split())
        if rec.get("ok") and len(en) >= 20:
            jobs.append({"key": f"{path.stem}_back", "request": {"messages": [{"role": "user", "content": f"{TO_ZH}\n\n{en}"}],
                                                                 "model": config.FREE, "temperature": 0.8, "max_tokens": 6000}})
    if jobs:
        print(len(jobs), "back translations", flush=True)
        run_jobs(jobs, folder, concurrency=8)
    time.sleep(20)
sys.exit(0)
