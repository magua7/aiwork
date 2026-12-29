"""一键复现：清洗 → 正则基线 → 模型抽取 → 评估 → 误差分析 → 统计 → 图表 → 报告表格。

默认不重新调用模型：仓库里保存了每次模型请求的原始返回（data/outputs/llm_raw/），
各脚本发现原始返回已存在时只重新解析，不联网也能复现评估、统计和全部图表。
加上 --llm 才会先删掉旧结果、真正调用模型，需要先在 .env 里配置 SILICONFLOW_API_KEY（Key 不要提交到仓库）。

用法：
    python run_all.py                  # 离线复现（不调用模型）
    python run_all.py --llm            # 重新调用模型（会覆盖 data/outputs 下的模型结果）
    python run_all.py --from evaluate  # 从某一步开始，跳过前面的步骤
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "outputs"
GOLD = ROOT / "data" / "annotations" / "gold.jsonl"
MAIN = "qwen27b_hints"
SMALL = "Qwen/Qwen3.5-9B"


def thinking_ids() -> str:
    """思考模式只在测试集的三分之一上跑（排序后每 3 条取 1 条），因为单次调用需要几分钟。"""
    ids = sorted(json.loads(line)["jd_id"] for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip())
    return ",".join(ids[::3])


def llm_runs() -> list[list[str]]:
    """主实验、各对照实验，以及“规则召回 + 模型逐项判定”的两组运行。"""
    return [
        ["src.extract_llm", "--run-tag", MAIN],
        ["src.extract_llm", "--run-tag", "qwen27b_nohints", "--no-hints"],
        ["src.extract_llm", "--run-tag", "qwen27b_structured", "--structured"],
        ["src.extract_llm", "--run-tag", "qwen27b_recall", "--recall"],
        ["src.extract_llm", "--run-tag", "qwen9b_hints", "--model", SMALL],
        ["src.extract_llm", "--run-tag", "qwen27b_thinking", "--thinking", "--thinking-budget", "3072",
         "--concurrency", "3", "--ids", thinking_ids()],
        ["src.hybrid_verify", "--run-tag", "hybrid9b", "--model", SMALL, "--class-from", "qwen9b_hints"],
        ["src.hybrid_verify", "--run-tag", "hybrid27b", "--class-from", MAIN],
    ]


STEPS = [
    ("clean", [["src.clean"]]),
    ("regex", [["src.extract_regex"]]),
    ("llm", llm_runs()),
    ("evaluate", [["src.evaluate"], ["src.error_analysis"]]),
    ("analyze", [["src.analyze"], ["src.role_profile"]]),
    ("figures", [["src.visualize"]]),
    ("tables", [["src.report_tables"], ["src.report_appendix"]]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="一键复现")
    parser.add_argument("--llm", action="store_true", help="重新调用模型（否则只用已保存的原始返回重新解析）")
    parser.add_argument("--from", dest="start", default="clean", choices=[name for name, _ in STEPS], help="从哪一步开始")
    args = parser.parse_args()

    started = False
    for name, commands in STEPS:
        started = started or name == args.start
        if not started:
            continue
        if name == "llm" and args.llm:         # 重新调用前清掉旧的模型结果；其余步骤的输出会被直接覆盖
            shutil.rmtree(OUT / "llm_raw", ignore_errors=True)
            for path in OUT.glob("llm_*"):
                path.unlink()
        for module_args in commands:
            print(f"\n=== {name}: python -m {' '.join(module_args[:2])} ===", flush=True)
            result = subprocess.run([sys.executable, "-m", *module_args], cwd=ROOT)
            if result.returncode:
                hint = "（没有模型原始返回，需要加 --llm 并配置 .env 里的 API Key）" if name == "llm" else ""
                raise SystemExit(f"步骤 {name} 失败，退出码 {result.returncode}{hint}")
    print("\n全部完成。报告在 report/main.tex，用 tectonic 或 xelatex 编译：cd report && tectonic main.tex")


if __name__ == "__main__":
    main()
