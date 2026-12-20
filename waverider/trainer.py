"""Training and evaluation, identical for every model.

Mini-batch Adam (batch 512, learning rate 1e-3, weight decay 1e-5), MSE loss, global
gradient-norm clipping at 1.0, at most 200 epochs, early stopping with patience 6 on the
validation loss, and the checkpoint with the lowest validation loss restored for testing.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from . import config
from .metrics import metrics

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            out.append(model(X[i:i + 4096]).squeeze(-1))
    return torch.cat(out)


def train_and_evaluate(name, ctor, univariate, data, site, h, out_dir,
                       seed=config.SEED, max_epochs=config.MAX_EPOCHS):
    """Train one model on one site and horizon, test it, and save its outputs.

    ctor builds the model from the number of input features; univariate models receive
    the power channel alone. Writes best_<tag>.pth, pred_<tag>.npy and history_<tag>.json
    to out_dir and returns one row of metrics.
    """
    os.makedirs(out_dir, exist_ok=True)
    X, y, persist, t, parts, cols = data
    Xs = X[:, :, :1] if univariate else X
    T = lambda a: torch.tensor(a, device=device)
    Xtr, ytr = T(Xs[parts['tr']]), T(y[parts['tr']])
    Xva, yva = T(Xs[parts['va']]), T(y[parts['va']])
    Xte = T(Xs[parts['te']])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ctor(Xs.shape[2]).to(device)
    opt = optim.Adam(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    crit = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, pat = float("inf"), None, 0, 0
    hist = dict(train=[], val=[])
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(device)
        tot = 0.0
        for i in range(0, len(Xtr), config.BATCH):
            idx = perm[i:i + config.BATCH]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr[idx]).squeeze(-1), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            opt.step()
            tot += loss.item() * len(idx)
        v = crit(predict(model, Xva), yva).item()
        hist['train'].append(tot / len(Xtr))
        hist['val'].append(v)
        if np.isfinite(v) and v < best:
            best, best_ep, pat = v, ep + 1, 0
            best_state = {k: q.detach().clone() for k, q in model.state_dict().items()}
        else:
            pat += 1
            if pat >= config.PATIENCE:
                break
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    tag = f"{name}_site{site}_h{h}"
    torch.save(best_state, os.path.join(out_dir, f"best_{tag}.pth"))
    predict(model, Xte)                              # warm-up pass with the timed shapes
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    p = predict(model, Xte)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.time() - t1) / len(Xte) * 1000 * 1000
    p = p.cpu().numpy()
    yt, pe = y[parts['te']], persist[parts['te']]
    np.save(os.path.join(out_dir, f"pred_{tag}.npy"), p)
    with open(os.path.join(out_dir, f"history_{tag}.json"), "w") as fh:
        json.dump(hist, fh)
    return dict(horizon=h, site=site, model=name,
                params=sum(q.numel() for q in model.parameters()),
                best_epoch=best_ep, epochs_run=len(hist['val']), train_s=round(train_s, 1),
                infer_ms_per_1000=round(infer_ms, 3), n_train=len(Xtr), n_test=len(Xte),
                val_RMSE=float(np.sqrt(best)), **metrics(yt, p, pe))
