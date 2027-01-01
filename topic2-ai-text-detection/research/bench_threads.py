"""微基准：MiniZH 配置在不同线程数下每步耗时（决定训练设置）。"""
import time

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.train_lm import CONFIG

for threads in (2, 4, 6, 8, 12):
    torch.set_num_threads(threads)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=2856, n_positions=192, n_embd=256, n_layer=6, n_head=8, n_inner=1024))
    x = torch.randint(0, 2856, (32, 192))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    times = []
    for i in range(4):
        t0 = time.time()
        loss = model(x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(time.time() - t0)
    print(f"threads={threads:2d} step times: {[round(t, 2) for t in times]}", flush=True)
