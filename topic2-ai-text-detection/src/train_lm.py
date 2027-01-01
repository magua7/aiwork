"""MiniZH：在 HC3 人类回答上从零训练的字符级小型因果语言模型（GPT-2 结构，约 600 万参数）。

用途：
  1. 困惑度 / 突发性 / Binoculars 检测器的打分模型（零样本，不用任何 AI 文本）；
  2. 水印实验的生成模型（见 src/watermark.py）。
训练数据只用 train / pool 划分题目下的人类回答；dev / test 的一道都不用，保证打分模型没见过评测文本。
两次不同随机种子（minizh_a、minizh_b）得到两个模型，作为 Binoculars 的“观察者 / 表演者”模型对。

用法：python -m src.train_lm --name minizh_a --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, Regex
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from src import data_hc3
from src.textutil import to_plain

ROOT = data_hc3.ROOT
MODELS = ROOT / "models"
HISTORY = ROOT / "data" / "outputs" / "lm"
MIN_CHAR_COUNT = 15
CONTEXT, BATCH, EPOCHS = 192, 32, 4
SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
# 规模按本机 CPU 实测定下：6 层 / 256 维每步 2.5 秒以上，一个模型要一个多小时；4 层 / 192 维约 0.9 秒。
CONFIG = dict(n_positions=CONTEXT, n_embd=192, n_layer=4, n_head=6, n_inner=768, resid_pdrop=0.1, embd_pdrop=0.1,
              attn_pdrop=0.1, activation_function="gelu_new")


def corpus() -> list[str]:
    """train / pool 题目下的全部人类回答（不限长度），转成纯文本。"""
    pairs = pd.read_csv(data_hc3.OUT)
    keep = set(pairs[pairs.split.isin(["train", "pool"])].question)
    texts = []
    for row in data_hc3.load().itertuples():
        if row.question in keep:
            texts.extend(t for t in (to_plain(a) for a in row.human) if len(t) >= 30)
    return texts


def build_tokenizer(texts: list[str]) -> PreTrainedTokenizerFast:
    counter = Counter(c for t in texts for c in t)
    chars = [c for c, k in counter.most_common() if k >= MIN_CHAR_COUNT and not c.isspace()]
    vocab = {tok: i for i, tok in enumerate(SPECIALS + chars + [" "])}
    core = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex(r"(.)"), behavior="isolated", invert=True)
    tok = PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]", bos_token="[BOS]",
                                  eos_token="[EOS]")
    return tok


def blocks_from(texts: list[str], tok: PreTrainedTokenizerFast, seed: int) -> list[list[int]]:
    bos, eos = tok.bos_token_id, tok.eos_token_id
    ids: list[int] = []
    for t in texts:
        ids.extend([bos, *tok(t, add_special_tokens=False)["input_ids"], eos])
    rng = random.Random(seed)
    blocks = [ids[i:i + CONTEXT] for i in range(0, len(ids) - CONTEXT + 1, CONTEXT)]
    rng.shuffle(blocks)
    return blocks


def evaluate(model, data: torch.Tensor) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for i in range(0, len(data), BATCH):
            x = data[i:i + BATCH]
            losses.append(model(x, labels=x).loss.item())
    model.train()
    return float(np.mean(losses))


def train(name: str, seed: int, epochs: int = EPOCHS, threads: int = 8) -> None:
    torch.set_num_threads(threads)
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    texts = corpus()
    tok = build_tokenizer(texts)
    blocks = blocks_from(texts, tok, seed)
    held = torch.tensor(blocks[: max(64, len(blocks) // 50)], dtype=torch.long)
    train_blocks = blocks[len(held):]
    steps_per_epoch = len(train_blocks) // BATCH
    total = steps_per_epoch * epochs
    print(f"[{name}] texts={len(texts):,} chars={sum(map(len, texts)):,} vocab={tok.vocab_size:,} blocks={len(blocks):,} "
          f"steps/epoch={steps_per_epoch:,} params=?", flush=True)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=tok.vocab_size, bos_token_id=tok.bos_token_id,
                                       eos_token_id=tok.eos_token_id, **CONFIG))
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(300, total // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = [{"step": 0, "loss_eval": evaluate(model, held), "loss_train": None}]
    model.train()
    step, started, running = 0, time.time(), []
    for epoch in range(epochs):
        order = torch.randperm(len(train_blocks))
        for start in range(0, len(order) - BATCH + 1, BATCH):
            x = torch.tensor([train_blocks[i] for i in order[start:start + BATCH]], dtype=torch.long)
            loss = model(x, labels=x).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running.append(loss.item())
            if step % 100 == 0 or step == total:
                elapsed = time.time() - started
                print(f"[{name}] step {step}/{total} loss {np.mean(running[-100:]):.3f} lr {scheduler.get_last_lr()[0]:.2e} "
                      f"{step * BATCH * CONTEXT / elapsed:,.0f} chars/s eta {(total - step) * elapsed / step / 60:.1f} min", flush=True)
                if step % 500 == 0 or step == total:
                    history.append({"step": step, "loss_eval": evaluate(model, held), "loss_train": float(np.mean(running[-100:]))})
    out = MODELS / name
    model.save_pretrained(out)
    tok.save_pretrained(out)
    final = evaluate(model, held)
    meta = {"name": name, "seed": seed, "params": params, "vocab_size": tok.vocab_size, "texts": len(texts),
            "chars": int(sum(map(len, texts))), "epochs": epochs, "steps": step, "context": CONTEXT, "batch": BATCH,
            "loss_eval_final": final, "ppl_per_char": math.exp(final), "bits_per_char": final / math.log(2),
            "train_minutes": round((time.time() - started) / 60, 1), "config": CONFIG}
    HISTORY.mkdir(parents=True, exist_ok=True)
    (HISTORY / f"{name}_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    (HISTORY / f"{name}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1), flush=True)


def load(name: str = "minizh_a") -> tuple[GPT2LMHeadModel, PreTrainedTokenizerFast]:
    path = Path(name) if Path(name).exists() else MODELS / name
    return GPT2LMHeadModel.from_pretrained(path), PreTrainedTokenizerFast.from_pretrained(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 MiniZH 字符级小语言模型")
    parser.add_argument("--name", default="minizh_a")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    train(args.name, args.seed, args.epochs, args.threads)


if __name__ == "__main__":
    main()
