"""一条命令复现全部离线分析（不调用模型接口；需要接口的步骤见 README）。

用法：python run_all.py            # 整理已有原始返回 → 打分 → 评估 → 图表 → 报告表格 → 测试
      python run_all.py --skip-lm  # 跳过需要本地 MiniZH 模型的步骤（lm_scores、watermark）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*cmd: str) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, "-W", "ignore", *cmd], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="复现全部离线分析")
    parser.add_argument("--skip-lm", action="store_true", help="跳过需要 MiniZH 的步骤")
    args = parser.parse_args()
    run("-m", "src.generate", "--generator", "all", "--collect-only")
    if (ROOT / "data" / "outputs" / "evade").exists():
        run("-m", "src.evade", "--collect-only")
    run("-m", "src.texts")
    run("-m", "src.score")
    if not args.skip_lm and (ROOT / "models" / "minizh_a").exists():
        run("-m", "src.lm_scores")
    run("-m", "src.evaluate")
    run("-m", "src.visualize")
    run("-m", "src.report_tables")
    run("-m", "unittest", "discover", "-s", "tests")
    run("-m", "src.usage")


if __name__ == "__main__":
    main()
