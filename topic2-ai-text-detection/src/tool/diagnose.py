"""“去 AI 味”辅助工具原型：AI 痕迹诊断 + 改写建议 + 可披露的改写记录。

定位：帮写作者看清自己文本里哪些地方带“AI 味”，并给出可操作的修改建议；确实需要自动改写时调用大模型，
但会同时生成一份可向教师 / 编辑披露的改写记录（原文哈希、使用的模型、时间、相似度）。
边界：**不提供**同形字替换、零宽字符这类“隐形扰动”——实验（报告第 6 节）表明它们只能骗过机器、骗不过人，
而且检测端一行 Unicode 预处理就能还原。

用法：python -m src.tool.diagnose 文件.txt            # 诊断报告 + 修改建议
      python -m src.tool.diagnose 文件.txt --json     # 机器可读
      python -m src.tool.diagnose 文件.txt --rewrite --out 记录.json   # 自动改写并生成改写记录
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.detectors import ROOT, StyleDetector, embed
from src.features import LABELS, feature_names, stylometric
from src.textutil import has_markdown, to_plain
from src.features import AI_PHRASES as AI_WORDS, CONNECTORS

OUT = ROOT / "data" / "outputs"
STATS = ROOT / "models" / "style_stats.json"
DEAI_PROMPT = ("请把下面这段文字改写成像作者自己写出来的，去掉“AI 味”：不要分点和套话，句子长短错落，用词自然具体，"
               "可以带一点个人语气；保持原意，不要新增编造的事实。只输出改写后的正文。")


def human_stats() -> dict[str, tuple[float, float]]:
    """训练集人类文本的风格特征均值与标准差（第一次运行时从 texts.csv 统计并缓存）。"""
    if STATS.exists():
        return {k: tuple(v) for k, v in json.loads(STATS.read_text(encoding="utf-8")).items()}
    texts = pd.read_csv(OUT / "texts.csv")
    rows = texts[(texts.split == "train") & (texts.generator == "human") & (texts.variant == "base")].plain.tolist()
    matrix = StyleDetector.matrix(rows[:800])
    stats = {f: [float(m), float(s)] for f, m, s in zip(feature_names(), matrix.mean(axis=0), matrix.std(axis=0))}
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    return {k: tuple(v) for k, v in stats.items()}


def load_detectors() -> dict[str, tuple[object, float]]:
    """已经训练好的监督检测器及其 dev 集上 FPR=5% 的阈值（models/*.pkl 与 data/outputs/metrics/main.csv）。"""
    main = pd.read_csv(OUT / "metrics" / "main.csv").set_index("detector")
    out = {}
    for name in ("ngram_svm", "style_lr", "embed_lr"):
        path = ROOT / "models" / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                out[name] = (pickle.load(f), float(main.loc[name, "thr5"]))
    return out


def sentence_profile(text: str, detector, window: int = 2) -> list[dict]:
    """按窗口句给每段打分（字符 n-gram 检测器），给写作者 / 教师看“哪一段最像 AI”。单句分数噪声大，只作定位提示。"""
    from src.textutil import sentences
    sents = sentences(text)
    profile = []
    for i in range(0, len(sents), window):
        chunk = "".join(sents[i:i + window])
        if len(chunk) >= 12:
            profile.append({"index": i // window + 1, "text": chunk[:60], "score": float(detector.score([chunk])[0])})
    return profile


def diagnose(text: str, with_detectors: bool = True) -> dict:
    plain = to_plain(text)
    feats = stylometric(plain)
    stats = human_stats()
    z = {f: (feats[f] - m) / s if s and np.isfinite(s) else 0.0 for f, (m, s) in stats.items()}
    report = {
        "chars": len(plain),
        "sentences": len(__import__("src.textutil", fromlist=["sentences"]).sentences(plain)),
        "markdown": has_markdown(text),
        "ai_phrases": sorted({w for w in AI_WORDS if w in plain}),
        "connectors": {w: plain.count(w) for w in CONNECTORS if w in plain},
        "feature_z": {f: round(float(v), 2) for f, v in z.items()},
        "detectors": {},
        "profile": [],
    }
    if with_detectors:
        for name, (detector, thr) in load_detectors().items():
            score = float(detector.score([plain])[0])
            report["detectors"][name] = {"score": round(score, 3), "threshold_fpr5": round(thr, 3), "flag": bool(score >= thr)}
        if "ngram_svm" in report["detectors"]:
            report["profile"] = sentence_profile(plain, load_detectors()["ngram_svm"][0])
    return report


def suggest(report: dict) -> list[str]:
    """由诊断结果生成修改建议（规则式，每条建议对应一个被触发的指标）。"""
    z, tips = report["feature_z"], []
    if report["markdown"]:
        tips.append("文本带列表 / 加粗 / 小标题等格式：改成段落叙述，这是最容易被看出来的痕迹。")
    if report["ai_phrases"]:
        tips.append(f"出现 AI 腔套话：{'、'.join(report['ai_phrases'][:6])}——删掉，或换成直接说事的话。")
    if z.get("connector_per_100", 0) > 1.0:
        tips.append(f"连接词偏多（每百字 {z['connector_per_100']:+.1f} 个标准差）：去掉一部分“首先 / 其次 / 此外 / 总之”，句子直接进入内容。")
    if z.get("sent_len_cv", 0) < -1.0:
        tips.append("句子长度太均匀：把长句拆短、把两个短句并成一句，制造长短起伏。")
    if z.get("short_sent_ratio", 0) < -1.0:
        tips.append("几乎没有短句：适当加入一两句很短的判断句。")
    if z.get("colloquial_per_100", 0) < -1.0:
        tips.append("全文没有口语词：按自己的说话习惯加一点“其实 / 就是 / 反正”，不要堆砌。")
    if z.get("first_person_per_100", 0) < -1.0:
        tips.append("没有第一人称：写出你自己的判断、选择理由或经历，而不是中立地罗列。")
    if z.get("colon_per_100", 0) > 1.0 or z.get("paren_per_100", 0) > 1.0:
        tips.append("冒号 / 括号解释偏多：把解释融进句子，少用“XX：YY”的定义式写法。")
    if z.get("repeat4", 0) > 1.0:
        tips.append("短语有重复：换掉反复出现的四字搭配。")
    if z.get("digit_per_100", 0) > 1.5:
        tips.append("数字偏多、过于“精确”：保留必要的，去掉装饰性的。")
    if not tips:
        tips.append("各项指标都在人类写作的常见范围内；再用朗读一遍检查拗口的地方。")
    return tips


def rewrite(text: str, model: str = "Qwen/Qwen3.5-9B") -> str:
    from src.llm import Client
    record = Client().chat([{"role": "user", "content": f"{DEAI_PROMPT}\n\n{text}"}], model=model, temperature=0.8,
                           max_tokens=2000, enable_thinking=False)
    if not record.get("ok"):
        raise RuntimeError(record.get("error"))
    return record["content"].strip()


def provenance(original: str, rewritten: str, model: str) -> dict:
    vec = embed([to_plain(original), to_plain(rewritten)])
    return {"tool": "ai-flavor-assistant", "model": model, "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "original_sha256": hashlib.sha256(original.encode()).hexdigest()[:16],
            "rewritten_sha256": hashlib.sha256(rewritten.encode()).hexdigest()[:16],
            "original_chars": len(original), "rewritten_chars": len(rewritten),
            "semantic_similarity": round(float(vec[0] @ vec[1]), 4),
            "operations": ["去除 AI 腔套话与列表格式", "调整句长起伏", "补充口语与个人语气（由模型完成，作者需逐句核对事实）"],
            "note": "本记录用于向教师或编辑披露 AI 辅助改写；模型改写可能改变事实细节，请作者逐句核对。"}


def render(report: dict, tips: list[str]) -> str:
    lines = [f"文本长度 {report['chars']} 字，{report['sentences']} 句；{'含' if report['markdown'] else '不含'} Markdown 格式。",
             "检测器：" + ("、".join(f"{k}={v['score']:+.2f}{'（标记）' if v['flag'] else ''}" for k, v in report["detectors"].items()) or "（未训练，先运行 python -m src.score）")]
    if report["ai_phrases"]:
        lines.append("AI 腔套话：" + "、".join(report["ai_phrases"]))
    hot = sorted(report["profile"], key=lambda p: -p["score"])[:3]
    if hot:
        lines.append("最像 AI 的片段：" + "；".join(f"第 {p['index']} 段（{p['score']:+.2f}）“{p['text']}…”" for p in hot))
    lines.append("修改建议：")
    lines.extend(f"  {i}. {t}" for i, t in enumerate(tips, 1))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 痕迹诊断与改写建议")
    parser.add_argument("path", nargs="?", default="-", help="文本文件；- 表示从标准输入读")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--rewrite", action="store_true", help="调用大模型自动改写")
    parser.add_argument("--out", default="", help="改写记录（JSON）的保存位置")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    args = parser.parse_args()
    text = Path(args.path).read_text(encoding="utf-8") if args.path != "-" else sys.stdin.read()
    report = diagnose(text)
    tips = suggest(report)
    if args.rewrite:
        new_text = rewrite(text, args.model)
        record = provenance(text, new_text, args.model)
        after = diagnose(new_text)
        if args.out:
            Path(args.out).write_text(json.dumps({**record, "before": report["detectors"], "after": after["detectors"]}, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps({"before": report, "after": after, "record": record}, ensure_ascii=False, indent=2))
        else:
            print(render(report, tips))
            print("\n===== 改写后（请逐句核对事实）=====\n" + new_text + "\n")
            print(render(after, suggest(after)))
            print("\n改写记录：" + json.dumps(record, ensure_ascii=False))
        return
    if args.json:
        print(json.dumps({**report, "tips": tips}, ensure_ascii=False, indent=2))
    else:
        print(render(report, tips))


if __name__ == "__main__":
    main()
