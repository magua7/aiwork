"""水印实验：在 MiniZH 上生成带绿名单水印的文本，再测量检测率和各种“去 AI 味”扰动对水印的影响。

方案（transformers 内置实现，Kirchenbauer 等 2023）：
  lefthash   上下文相关绿名单（论文算法 2）：以上一个 token 为种子，把词表按 γ 划出绿名单，绿名单 logit 加 δ
  selfhash   静态绿名单：以 token 自身为种子，等价于全局固定的绿名单（Unigram 类水印）
生成温度 1.0、不做 top-k / top-p 截断（截断会改变绿名单比例，偏离检测的零假设）。
检测：WatermarkDetector 的 z 分数，z ≥ 4 判为带水印（单侧 p ≈ 3×10⁻⁵）。
扰动：随机换字（10% / 20% / 30%）、随机删字 30%、插入零宽字符、让 Qwen3.5-9B 改写（“去 AI 味”）。
质量代价：用另一个 MiniZH（minizh_b）计算文本的每字符比特数，看 δ 对流畅度的影响。

说明：MiniZH 只有约 240 万参数，生成的中文只是“局部通顺”，这里验证的是水印机制及其脆弱性，不代表大模型上的效果。

用法：python -m src.watermark [--skip-generate] [--skip-paraphrase]
"""
from __future__ import annotations

import argparse
import json
import random
import zlib

import numpy as np
import pandas as pd
import torch
from transformers import WatermarkDetector, WatermarkLogitsProcessor, WatermarkingConfig
from transformers.generation.logits_process import LogitsProcessorList

from src import data_hc3
from src.llm import run_jobs
from src.texts import OUT
from src.train_lm import load
from src.watermark_attacks import ATTACKS

ROOT = data_hc3.ROOT
WM_DIR = OUT / "watermark"
N_PROMPTS, NEW_TOKENS, PREFIX, N_PARAPHRASE = 60, 150, 16, 30
SCHEMES = ("lefthash", "selfhash")
BIASES = (1.0, 2.0, 4.0)
DETECT_Z = 4.0
PARAPHRASE = "请改写下面这段文字，保持原意，换一种更自然的说法。只输出改写后的正文。"


def config_for(scheme: str, bias: float) -> WatermarkingConfig:
    return WatermarkingConfig(greenlist_ratio=0.5, bias=bias, hashing_key=15485863, seeding_scheme=scheme)


def prompts(limit: int | None = None) -> list[str]:
    pairs = pd.read_csv(data_hc3.OUT)
    pool = pairs[pairs.split == "pool"].sample(N_PROMPTS, random_state=7)
    return [h[:PREFIX] for h in (pool.human if limit is None else pool.human.iloc[:limit])]


def generate(model, tok, prompt: str, scheme: str | None, bias: float) -> tuple[str, list[int]]:
    processors = LogitsProcessorList([])
    if scheme:
        processors = LogitsProcessorList([WatermarkLogitsProcessor(vocab_size=tok.vocab_size, device="cpu", greenlist_ratio=0.5,
                                                                   bias=bias, hashing_key=15485863, seeding_scheme=scheme)])
    ids = tok(prompt, return_tensors="pt").input_ids
    torch.manual_seed(zlib.crc32(f"{prompt}|{scheme}|{bias}".encode()))
    out = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                         logits_processor=processors, pad_token_id=tok.pad_token_id)
    new = out[0, ids.shape[1]:].tolist()
    # WordLevel 解码会在 token 之间加空格；不去掉的话重新分词时空格会成为 token，打乱 lefthash 的上下文种子
    return "".join(tok.decode(new).split()), new


def z_score(config: WatermarkingConfig, model_config, tok, text: str) -> float:
    detector = WatermarkDetector(model_config, device="cpu", watermarking_config=config)
    ids = tok("".join(text.split()), return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] < 10:
        return float("nan")
    return float(detector(ids, z_threshold=DETECT_Z, return_dict=True).z_score.item())


def build_texts(model, tok) -> pd.DataFrame:
    conditions = [("clean", None, 0.0)] + [(s, s, b) for s in SCHEMES for b in BIASES]
    rows = []
    for i, prompt in enumerate(prompts()):
        for name, scheme, bias in conditions:
            text, ids = generate(model, tok, prompt, scheme, bias)
            rows.append({"pid": i, "prompt": prompt, "condition": name if scheme is None else f"{name}_{bias:g}", "scheme": scheme or "",
                         "bias": bias, "text": text, "n_tokens": len(ids)})
        print(f"  prompt {i + 1}/{N_PROMPTS}", flush=True)
    return pd.DataFrame(rows)


def paraphrase(texts: pd.DataFrame, concurrency: int = 4) -> pd.DataFrame:
    """让 Qwen3.5-9B 改写前 N_PARAPHRASE 条（三种条件各一份），结果存 watermarked 文本目录下的 para/。"""
    subset = texts[(texts.pid < N_PARAPHRASE) & texts.condition.isin(["clean", "lefthash_2", "selfhash_2"])]
    jobs = [{"key": f"{r.condition}_{r.pid}", "request": {"messages": [{"role": "user", "content": f"{PARAPHRASE}\n\n{r.text}"}],
                                                         "model": "Qwen/Qwen3.5-9B", "temperature": 0.8, "max_tokens": 800, "enable_thinking": False}}
            for r in subset.itertuples()]
    run_jobs(jobs, WM_DIR / "para", concurrency=concurrency)
    out = subset[["pid", "condition"]].copy()
    out["text"] = [json.loads((WM_DIR / "para" / f"{j['key']}.json").read_text(encoding="utf-8")).get("content") or "" for j in jobs]
    out = out[out.text.str.len() >= 30]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="绿名单水印生成、检测与扰动实验")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--skip-paraphrase", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="只用前 N 个提示词（试跑）")
    args = parser.parse_args()
    if args.limit:
        globals()["N_PROMPTS"] = args.limit
        globals()["N_PARAPHRASE"] = min(N_PARAPHRASE, args.limit)
    WM_DIR.mkdir(parents=True, exist_ok=True)
    model, tok = load("minizh_a")
    model.eval()
    torch.set_num_threads(4)
    path = WM_DIR / ("texts_test.csv" if args.limit else "texts.csv")
    if args.skip_generate and path.exists():
        texts = pd.read_csv(path)
    else:
        texts = build_texts(model, tok)
        texts.to_csv(path, index=False, encoding="utf-8")
    from src.lm_scores import char_nll
    scorer, stok = load("minizh_b") if (OUT / "lm" / "minizh_b_meta.json").exists() else (model, tok)
    scorer.eval()
    texts["bits_per_char"] = [float(char_nll(scorer, stok, t).mean() / np.log(2)) for t in texts.text]
    texts.to_csv(path, index=False, encoding="utf-8")
    para = None if args.skip_paraphrase else paraphrase(texts)
    results = []
    for scheme in SCHEMES:
        config = config_for(scheme, 2.0)
        for condition, part in texts.groupby("condition"):
            if condition != "clean" and part.scheme.iloc[0] != scheme:
                continue
            for attack, fn in {"none": lambda t, rng: t, **ATTACKS}.items():
                z = np.array([z_score(config, model.config, tok, fn(t, random.Random(pid))) for t, pid in zip(part.text, part.pid)])
                results.append({"scheme": scheme, "condition": condition, "attack": attack, "detect_rate": float(np.mean(z >= DETECT_Z)),
                                "z_mean": float(np.nanmean(z)), "n": int(len(z))})
            if para is not None:
                sub = para[para.condition == condition]
                if len(sub):
                    z = np.array([z_score(config, model.config, tok, t) for t in sub.text])
                    results.append({"scheme": scheme, "condition": condition, "attack": "paraphrase", "detect_rate": float(np.mean(z >= DETECT_Z)),
                                    "z_mean": float(np.nanmean(z)), "n": int(len(z))})
            print(f"  {scheme}/{condition} done", flush=True)
    # 用未加水印的同条件文本做对照，算 AUROC（z 分数区分水印 / 无水印的能力）
    from sklearn.metrics import roc_auc_score
    for scheme in SCHEMES:
        config = config_for(scheme, 2.0)
        pairs_ = [(0, z_score(config, model.config, tok, t)) for t in texts[texts.condition == "clean"].text]
        pairs_ += [(1, z_score(config, model.config, tok, t)) for t in texts[texts.condition == f"{scheme}_2"].text]
        pairs_ = [(y, z) for y, z in pairs_ if not np.isnan(z)]
        if len(set(y for y, _ in pairs_)) == 2:
            results.append({"scheme": scheme, "condition": f"{scheme}_2", "attack": "AUROC_vs_clean", "detect_rate": roc_auc_score([y for y, _ in pairs_], [z for _, z in pairs_]),
                            "z_mean": float(np.mean([z for y, z in pairs_ if y == 1])), "n": sum(y for y, _ in pairs_)})
    results = pd.DataFrame(results)
    results.to_csv(WM_DIR / "metrics.csv", index=False, encoding="utf-8")
    print(results.round(3).to_string())
    print(texts.groupby("condition").bits_per_char.mean().round(3).to_string())


if __name__ == "__main__":
    main()
