"""训练监督式检测器，给 texts.csv 里的全部文本打分。

输出 data/outputs/scores/<检测器>.csv（tid, score），以及给报告用的可解释性表格
（ngram 的指示性 n-gram、风格特征的均值与系数）。模型对象保存在 models/（不入库，可重训）。
另外对 e5_homoglyph 与 base 行用 defended 文本再打一次分（scores/<检测器>_defended.csv），
用来验证检测端的 Unicode 预处理能否化解同形字 / 零宽字符攻击。

用法：python -m src.score
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd

from src.detectors import ROOT, SUPERVISED, StyleDetector, training_rows
from src.texts import OUT, TEXTS

SCORES = OUT / "scores"


def save(name: str, tids: pd.Series, scores: np.ndarray) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tid": tids, "score": scores}).to_csv(SCORES / f"{name}.csv", index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="训练监督式检测器并打分")
    parser.add_argument("--skip-defended", action="store_true")
    args = parser.parse_args()
    texts = pd.read_csv(TEXTS)
    train = training_rows(texts, "train")
    labels = (train.label == "ai").astype(int).values
    print(f"train rows: {len(train)} (ai={labels.sum()}, human={(labels == 0).sum()})")
    plain = list(texts.plain)
    names = dict(SUPERVISED)
    try:                                                    # 句向量依赖向量化接口；接口不可用（余额不足等）时跳过
        from src.detectors import embed
        embed(["连通性测试"])
    except Exception as exc:                                # noqa: BLE001
        print(f"embedding API unavailable ({str(exc)[:80]}); skipping embed_lr")
        names.pop("embed_lr", None)
    for name, cls in names.items():
        started = time.time()
        detector = cls().fit(list(train.plain), labels)
        save(name, texts.tid, detector.score(plain))
        if isinstance(detector, StyleDetector):
            coef = detector.coefficients()
            human_mean = detector.scaler.transform(detector.matrix(list(train[labels == 0].plain))).mean(axis=0)
            ai_mean = detector.scaler.transform(detector.matrix(list(train[labels == 1].plain))).mean(axis=0)
            coef["z_human"], coef["z_ai"] = human_mean, ai_mean
            coef.to_csv(OUT / "style_coef.csv", index=False, encoding="utf-8")
        elif hasattr(detector, "top_features"):
            detector.top_features(30).to_csv(OUT / "ngram_top.csv", index=False, encoding="utf-8")
        with open(ROOT / "models" / f"{name}.pkl", "wb") as f:
            pickle.dump(detector, f)
        print(f"  {name}: scored {len(texts)} rows in {time.time() - started:.1f}s")
        if not args.skip_defended:
            mask = texts.variant.isin(["e5_homoglyph", "base"])
            save(f"{name}_defended", texts.tid[mask], detector.score(list(texts.defended[mask])))


if __name__ == "__main__":
    main()
