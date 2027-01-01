"""一次性：纯文本规范化改动后，离线重跑整条流水线（不再调用付费接口；LLM 判别分数沿用已有的按 tid 保存的结果）。
texts → score → lm_scores → judge --task dna（只重算分数，重生成结果已缓存）→ evaluate → visualize → report_tables → report_appendix
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [["-m", "src.texts"], ["-m", "src.score"], ["-m", "src.lm_scores"], ["-m", "src.judge", "--task", "dna"],
         ["-m", "src.evaluate"], ["-m", "src.visualize"], ["-m", "src.report_tables"], ["-m", "src.report_appendix"]]
for step in STEPS:
    started = time.time()
    print("\n$", " ".join(step), flush=True)
    result = subprocess.run([sys.executable, "-W", "ignore", *step], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    tail = "\n".join(line for line in result.stdout.splitlines() if "Loading weights" not in line)[-600:]
    print(tail, flush=True)
    if result.returncode != 0:
        print("STDERR:", result.stderr[-1500:], flush=True)
        sys.exit(1)
    print(f"[done in {time.time() - started:.0f}s]", flush=True)
print("PIPELINE_DONE", flush=True)
