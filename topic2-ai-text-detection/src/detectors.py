"""监督式检测器（在 train 划分上训练，分数越高越像 AI）。

  NgramDetector  字符 1–3 元组 TF-IDF + 线性 SVM：捕捉词面习惯（“值得注意的是”这类套话、搭配）
  StyleDetector  风格计量特征（src/features.py）+ 逻辑回归：可解释，系数能直接写进报告
  EmbedDetector  bge-m3 句向量 + 逻辑回归：语义层面的“平均化”倾向
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src import config
from src.features import LABELS, feature_names, stylometric
from src.llm import Client

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models" / "emb_cache"
EMB_MODEL = "BAAI/bge-m3"


def embed(texts: list[str], model: str = EMB_MODEL) -> np.ndarray:
    """bge-m3 向量（1024 维，L2 归一化），按文本哈希缓存在 models/emb_cache（不入库，可随时重算）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"{model.split('/')[-1]}.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        for attempt in range(3):                                 # 另一个进程可能正在重写缓存文件，读到不完整的文件就重试
            try:
                with np.load(cache_path) as data:
                    cache = {k: data[k] for k in data.files}
                break
            except OSError:                                      # zipfile.BadZipFile 是 OSError 的子类
                time.sleep(2)
    missing = [t for t in dict.fromkeys(texts) if hashlib.sha1(t.encode()).hexdigest() not in cache]
    if missing:
        client = Client()
        vectors = client.embed(missing, model=model)
        for text, vec in zip(missing, vectors):
            vec = np.asarray(vec, dtype=np.float32)
            cache[hashlib.sha1(text.encode()).hexdigest()] = vec / np.linalg.norm(vec)
        tmp_path = cache_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, **cache)                              # 先写临时文件再原子替换，避免并发读到半个文件
        os.replace(tmp_path, cache_path)
    return np.stack([cache[hashlib.sha1(t.encode()).hexdigest()] for t in texts])


class NgramDetector:
    name = "ngram_svm"

    def __init__(self, C: float = 0.5) -> None:
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, sublinear_tf=True, max_features=80000)
        self.clf = LinearSVC(C=C, class_weight="balanced")     # train 划分里人类样本多于 AI 样本，按类加权

    def fit(self, texts: list[str], labels: np.ndarray) -> "NgramDetector":
        self.clf.fit(self.vec.fit_transform(texts), labels)
        return self

    def score(self, texts: list[str]) -> np.ndarray:
        return self.clf.decision_function(self.vec.transform(texts))

    def top_features(self, k: int = 30) -> pd.DataFrame:
        coef, names = self.clf.coef_[0], self.vec.get_feature_names_out()
        order = np.argsort(coef)
        return pd.DataFrame([{"ngram": names[i], "weight": float(coef[i]), "side": "AI" if coef[i] > 0 else "人类"}
                             for i in [*order[:k][::-1], *order[-k:]]])


class StyleDetector:
    name = "style_lr"

    def __init__(self, C: float = 0.5) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")

    @staticmethod
    def matrix(texts: list[str]) -> np.ndarray:
        return np.array([[stylometric(t)[f] for f in feature_names()] for t in texts])

    def fit(self, texts: list[str], labels: np.ndarray) -> "StyleDetector":
        self.clf.fit(self.scaler.fit_transform(self.matrix(texts)), labels)
        return self

    def score(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(self.matrix(texts)))[:, 1]

    def coefficients(self) -> pd.DataFrame:
        mean, scale = self.scaler.mean_, self.scaler.scale_
        return pd.DataFrame([{"feature": f, "label": LABELS[f], "coef": c, "mean_human": mean[i], "mean_ai": None}
                             for i, (f, c) in enumerate(zip(feature_names(), self.clf.coef_[0]))])


class EmbedDetector:
    name = "embed_lr"

    def __init__(self, C: float = 1.0) -> None:
        self.clf = LogisticRegression(C=C, max_iter=5000)

    def fit(self, texts: list[str], labels: np.ndarray) -> "EmbedDetector":
        self.clf.fit(embed(texts), labels)
        return self

    def score(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(embed(texts))[:, 1]


SUPERVISED = {"ngram_svm": NgramDetector, "style_lr": StyleDetector, "embed_lr": EmbedDetector}


def training_rows(texts: pd.DataFrame, split: str, generators: tuple[str, ...] = (config.MAIN, "human")) -> pd.DataFrame:
    """某个划分里、base 变体、只含指定生成器（AI）与 human 的行。"""
    return texts[(texts.split == split) & (texts.variant == "base") & texts.generator.isin(generators) & texts.label.isin(["ai", "human"])]
