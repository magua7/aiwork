"""教师端多模态研判流程（演示程序）。

思路：检测结果只是证据之一。流程把三路证据放在一起——
  1. 检测器分数（多信号融合后的 P(AI)，并按“真实使用 AI 的基础率”做后验修正，避免基础率谬误）
  2. 过程证据（草稿、版本历史、引用核对；默认按“无”处理，不替学生假设有好证据）
  3. 现场核验（面谈复述、当场改写）
输出的是“风险等级 + 下一步建议取证动作”，而不是“是否作弊”的结论。

用法：python -m src.workflow 文件.txt [--prevalence 0.2] [--process none|weak|strong] [--oral untested|consistent|inconsistent]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.textutil import to_plain, sentences
from src.tool.diagnose import load_detectors

OUT = Path(__file__).resolve().parents[1] / "data" / "outputs"
PROCESS = {"none": 1.0, "weak": 0.6, "strong": 0.25}         # 过程证据对“AI 概率”的似然比修正（经验值，可由院系自行标定）
ORAL = {"untested": 1.0, "consistent": 0.5, "inconsistent": 2.5}


def fuse(scores: dict[str, float]) -> float:
    """把各检测器分数用 dev 上学到的融合模型合成为一个 P(AI)（与 src.evaluate.fusion 一致的思路）。"""
    path = OUT / "metrics" / "fusion_model.json"
    if not path.exists():
        raise SystemExit("缺少融合模型：请先运行 python -m src.evaluate")
    model = json.loads(path.read_text(encoding="utf-8"))
    names, mean, std = model["names"], np.array(model["mean"]), np.array(model["std"])
    # 演示程序只在本地算了部分检测器；缺失的信号（LLM 判别、重生成比对）按训练集均值处理，即标准化后为 0
    z = np.array([(scores.get(n, m) - m) / s for n, m, s in zip(names, mean, std)])
    logit = float(z @ np.array(model["coef"]) + model["intercept"])
    return float(1 / (1 + np.exp(-logit)))


def posterior(p: float, prevalence: float, process: str = "none", oral: str = "untested") -> float:
    """按基础率和其他证据做贝叶斯修正。p 来自“AI 与人类各半”的评测集，直接拿来当个人概率会高估。"""
    odds = p / max(1 - p, 1e-9)
    prior_odds = prevalence / (1 - prevalence)
    calibrated = odds * prior_odds            # 检测器在 1:1 样本上给出的似然比 × 真实基础率的先验 odds
    calibrated *= PROCESS[process] * ORAL[oral]
    return calibrated / (1 + calibrated)


def tier(p: float, process: str) -> tuple[str, list[str]]:
    if p < 0.3:
        return "低", ["不做处理，不记录", "如课程要求披露 AI 使用情况，按常规提醒全班"]
    if p < 0.7:
        return "中", ["请学生提供写作过程材料（提纲、草稿、版本历史、参考资料清单）", "不公开点名、不在成绩中体现", "材料充分则到此为止"]
    return "高", ["安排面谈：请学生口头复述主要内容并解释关键概念", "给出一段相关材料请其当场改写或续写", "结合过程证据综合判断；仍不充分时按课程规定处理并允许申辩"]


def profile(text: str) -> list[dict]:
    """逐段（两句一组）的检测器分数，用于定位可疑片段；只作提示，不作结论。"""
    detectors = load_detectors()
    if "ngram_svm" not in detectors:
        return []
    detector = detectors["ngram_svm"][0]
    sents = sentences(to_plain(text))
    out = []
    for i in range(0, len(sents), 2):
        chunk = "".join(sents[i:i + 2])
        if len(chunk) >= 12:
            out.append({"segment": i // 2 + 1, "text": chunk[:50], "score": round(float(detector.score([chunk])[0]), 3)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="教师端多模态研判流程演示")
    parser.add_argument("path")
    parser.add_argument("--prevalence", type=float, default=0.2, help="课程中真实使用 AI 的估计比例")
    parser.add_argument("--process", default="none", choices=list(PROCESS))
    parser.add_argument("--oral", default="untested", choices=list(ORAL))
    args = parser.parse_args()
    text = Path(args.path).read_text(encoding="utf-8")
    plain = to_plain(text)
    raw = {name: float(det.score([plain])[0]) for name, (det, _) in load_detectors().items()}
    p = fuse(raw)
    post = posterior(p, args.prevalence, args.process, args.oral)
    level, actions = tier(post, args.process)
    hot = sorted(profile(text), key=lambda s: -s["score"])[:3]
    report = {"detector_scores": {k: round(v, 3) for k, v in raw.items()}, "p_ai_fused": round(p, 3),
              "assumed_prevalence": args.prevalence, "process_evidence": args.process, "oral_check": args.oral,
              "posterior": round(post, 3), "risk_tier": level, "next_steps": actions, "most_suspicious_segments": hot,
              "caveat": "本结果只是筛查线索：检测器有误报与漏报，也可能被改写绕过；不得仅凭分数认定作弊。"}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
