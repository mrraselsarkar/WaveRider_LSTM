"""Cost of every model under one GPU state (Table 7 of the paper).

On Site 4 at the 15-minute horizon, with the batch size and optimizer of the main
comparison: one warm-up epoch, then the mean of three timed epochs, the inference time
per 1,000 test windows (median of five passes) and the peak GPU memory.

    python scripts/benchmark_cost.py
Writes runs/main/timing.csv.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from waverider import config
from waverider.data import build_samples
from waverider.models import MODELS
from waverider.trainer import device, predict


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench(name, data, timed_epochs=3, infer_reps=5):
    X, y, persist, t, parts, cols = data
    ctor, univariate = MODELS[name]
    Xs = X[:, :, :1] if univariate else X
    Xtr = torch.tensor(Xs[parts['tr']], device=device)
    ytr = torch.tensor(y[parts['tr']], device=device)
    Xte = torch.tensor(Xs[parts['te']], device=device)
    torch.manual_seed(config.SEED)
    model = ctor(Xs.shape[2]).to(device)
    opt = optim.Adam(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    crit = nn.MSELoss()
    gen = torch.Generator().manual_seed(config.SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for ep in range(1 + timed_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(device)
        sync()
        t0 = time.time()
        for i in range(0, len(Xtr), config.BATCH):
            idx = perm[i:i + config.BATCH]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr[idx]).squeeze(-1), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            opt.step()
        sync()
        if ep > 0:
            times.append(time.time() - t0)
    predict(model, Xte)
    inf = []
    for _ in range(infer_reps):
        sync()
        t1 = time.time()
        predict(model, Xte)
        sync()
        inf.append((time.time() - t1) / len(Xte) * 1e6)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    return dict(model=name, params=sum(q.numel() for q in model.parameters()),
                epoch_s=float(np.mean(times)), infer_ms_per_1000=float(np.median(inf)),
                peak_mem_MB=round(mem, 1), n_train=len(Xtr), n_test=len(Xte))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--out", default=str(config.RUNS_DIR / "main"))
    args = ap.parse_args()
    data = build_samples(args.site, args.horizon, args.data_dir)
    rows = []
    for name in MODELS:
        res = bench(name, data)
        rows.append(res)
        print(f"{name:14s} params={res['params']:>9,d} epoch={res['epoch_s']:7.2f}s "
              f"infer={res['infer_ms_per_1000']:8.3f} ms/1000 mem={res['peak_mem_MB']:.0f} MB", flush=True)
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "timing.csv"), index=False)
    print("done:", os.path.join(args.out, "timing.csv"))


if __name__ == "__main__":
    main()
