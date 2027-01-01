"""零样本打分：困惑度、突发性、Binoculars。打分模型是 src/train_lm.py 训练的 MiniZH。

  ppl_bits    负的每字符平均负对数似然（bit）：文献前提是 AI 文本更“可预测”、困惑度更低，取负后分数越高越像 AI
  burst       突发性：各句平均负对数似然的标准差；人类文本句子之间起伏更大
  binoculars  Hans 等 2024：log(困惑度) / 观察者—表演者交叉熵，越低越像 AI（这里取负号，保持“分数高 = AI”）
分数越高越像 AI，输出 data/outputs/scores/<name>.csv。

用法：python -m src.lm_scores
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.texts import OUT, TEXTS
from src.textutil import sentences
from src.train_lm import CONTEXT, load

SCORES = OUT / "scores"


def char_nll(model, tok, text: str) -> np.ndarray:
    """逐字符负对数似然（自然对数），第 i 个位置对应 text[i]。"""
    ids = tok(text, add_special_tokens=False)["input_ids"][: CONTEXT - 1]
    x = torch.tensor([[tok.bos_token_id, *ids]])
    with torch.no_grad():
        logits = model(x).logits[0][:-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    return (-logp[torch.arange(len(ids)), torch.tensor(ids)]).numpy()


def cross_entropy(model_a, model_b, tok, text: str) -> float:
    """观察者分布下表演者的平均交叉熵：−Σ_v p_a(v) log p_b(v)，对位置取平均。"""
    ids = tok(text, add_special_tokens=False)["input_ids"][: CONTEXT - 1]
    x = torch.tensor([[tok.bos_token_id, *ids]])
    with torch.no_grad():
        la = torch.log_softmax(model_a(x).logits[0][:-1].float(), dim=-1)
        lb = torch.log_softmax(model_b(x).logits[0][:-1].float(), dim=-1)
    return float(-(la.exp() * lb).sum(dim=-1).mean())


def burstiness(nll: np.ndarray, text: str) -> float:
    bounds, pos = [], 0
    for s in sentences(text):
        bounds.append((pos, pos + len(s)))
        pos += len(s)
    if pos != len(nll):                                   # 分句长度与 token 数不一致时退化为等分
        bounds = [(i, i + 1) for i in range(len(nll))]
    means = [nll[a:b].mean() for a, b in bounds if b > a]
    return float(np.std(means)) if len(means) > 1 else 0.0


def main() -> None:
    torch.set_num_threads(4)
    texts = pd.read_csv(TEXTS)
    model_a, tok = load("minizh_a")
    model_a.eval()
    have_b = (OUT / "lm" / "minizh_b_meta.json").exists()
    if have_b:
        model_b, _ = load("minizh_b")
        model_b.eval()
    ppl, burst, binoc = [], [], []
    for i, t in enumerate(texts.itertuples()):
        nll = char_nll(model_a, tok, t.plain)
        ppl.append(-float(nll.mean() / np.log(2)))        # 文献前提：AI 文本困惑度更低，所以分数取负（越高越像 AI）
        burst.append(-burstiness(nll, t.plain))
        binoc.append(-np.log(float(nll.mean())) / cross_entropy(model_a, model_b, tok, t.plain) if have_b else np.nan)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(texts)}", flush=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tid": texts.tid, "score": ppl}).to_csv(SCORES / "ppl_bits.csv", index=False, encoding="utf-8")
    pd.DataFrame({"tid": texts.tid, "score": burst}).to_csv(SCORES / "burst.csv", index=False, encoding="utf-8")
    pd.DataFrame({"tid": texts.tid, "score": binoc}).to_csv(SCORES / "binoculars.csv", index=False, encoding="utf-8")
    print("scored", len(texts), "rows; binoculars:", "yes" if have_b else "no (minizh_b missing)")


if __name__ == "__main__":
    main()
