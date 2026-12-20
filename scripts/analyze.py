"""Inference-only analyses of the trained checkpoints (no retraining).

  scalars     learned mixing weights alpha, beta and gamma of all 16 WaveRider checkpoints
  gates       share of the wave term in every gate at 15 minutes, and the hour-of-day
              profile of amplitude, frequency and phase of the first-layer input gate
  cellpath    residual gain |beta| ||W_r||_2, range of the forget-gate values, and the norm
              of the product of the cell-path Jacobians over the last k steps of the window
  robustness  10, 20 and 30 % of the test-input entries set to zero (Table 6 of the paper)

    python scripts/analyze.py                       # everything
    python scripts/analyze.py --what robustness
Reads the checkpoints in runs/main/ and writes learned_scalars.csv, wavegate_activity.csv,
wavegate_hourly.csv, cellpath_scalars.csv, cellpath_gates.csv, cellpath_jacobian.csv and
robustness.csv next to them.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from waverider import config
from waverider.data import build_samples
from waverider.models import MODELS, PROPOSED
from waverider.models import waverider as wr
from waverider.trainer import device, predict as _predict

GATES = ["forget_gate", "input_gate", "output_gate"]
LEVELS = [0.0, 0.1, 0.2, 0.3]
SPANS = [1, 4, 16, 47]
REC = {}


def load(name, site, h, d, runs):
    ctor, univariate = MODELS[name]
    model = ctor(d).to(device)
    sd = torch.load(os.path.join(runs, f"best_{name}_site{site}_h{h}.pth"),
                    map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model, univariate


def predict(model, X):
    torch.manual_seed(config.SEED)                 # ProbSparse attention samples keys at inference
    return _predict(model, torch.tensor(X, device=device)).cpu().numpy()


# ---- learned scalars -----------------------------------------------------------------------
def scalars(runs, out):
    rows = []
    for h in config.HORIZONS:
        for site in config.SITES:
            sd = torch.load(os.path.join(runs, f"best_{PROPOSED}_site{site}_h{h}.pth"),
                            map_location="cpu", weights_only=True)
            row = dict(site=site, horizon=h, gamma=float(sd["lstm.gamma"]))
            for l in range(2):
                row[f"beta_L{l + 1}"] = float(sd[f"lstm.cells.{l}.beta"])
                for g in GATES:
                    row[f"alpha_L{l + 1}_{g}"] = float(sd[f"lstm.cells.{l}.{g}.alpha"])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "learned_scalars.csv"), index=False)
    print(df.round(4).to_string())


# ---- wave-gate activity --------------------------------------------------------------------
def recording_gate(self, x, h, t):
    cat = torch.cat([x, h], dim=1)
    freq = torch.sigmoid(self.freq_linear(cat))
    phase = torch.tanh(self.phase_linear(cat))
    amp = torch.sigmoid(self.amplitude_linear(cat))
    t_emb = self.time_embed(self.pe[t])
    wave = self.alpha * amp * torch.sin(freq * t_emb.unsqueeze(0) + phase)
    trad = torch.sigmoid(self.traditional_gate(cat))
    s = REC.setdefault(self._name, dict(wave=0.0, trad=0.0, n=0, amp=[], freq=[], phase=[]))
    s["wave"] += float(wave.abs().sum())
    s["trad"] += float(trad.sum())
    s["n"] += wave.numel()
    if t == config.WINDOW - 1:
        s["amp"].append(amp.mean(1).cpu())
        s["freq"].append(freq.mean(1).cpu())
        s["phase"].append(phase.mean(1).cpu())
    return trad + wave


def gates(runs, out, data_dir):
    orig = wr.WaveGate.forward
    wr.WaveGate.forward = recording_gate
    act, hourly = [], []
    try:
        for site in config.SITES:
            X, y, persist, t, parts, cols = build_samples(site, 1, data_dir)
            model, _ = load(PROPOSED, site, 1, X.shape[2], runs)
            for l, cell in enumerate(model.lstm.cells):
                for g in GATES:
                    getattr(cell, g)._name = f"L{l + 1}_{g}"
            REC.clear()
            predict(model, X[parts["te"]])
            for name, s in REC.items():
                act.append(dict(site=site, gate=name, mean_abs_wave=s["wave"] / s["n"],
                                mean_sigmoid=s["trad"] / s["n"],
                                wave_share=s["wave"] / (s["wave"] + s["trad"])))
            if site in (1, 6):
                last = pd.to_datetime(t[parts["te"]]) - pd.Timedelta(minutes=15)
                hb = np.asarray(last.hour)
                s = REC["L1_input_gate"]
                amp, fr, ph = (torch.cat(s[k]).numpy() for k in ("amp", "freq", "phase"))
                for hr in range(24):
                    m = hb == hr
                    hourly.append(dict(site=site, hour=hr, amp=amp[m].mean(), freq=fr[m].mean(),
                                       phase=ph[m].mean(), power=y[parts["te"]][m].mean()))
            print(f"gates: site {site} done", flush=True)
    finally:
        wr.WaveGate.forward = orig
    act = pd.DataFrame(act)
    act.to_csv(os.path.join(out, "wavegate_activity.csv"), index=False)
    pd.DataFrame(hourly).to_csv(os.path.join(out, "wavegate_hourly.csv"), index=False)
    print(act.groupby("gate")[["mean_abs_wave", "mean_sigmoid", "wave_share"]].mean().round(4))


# ---- cell path -----------------------------------------------------------------------------
def recording_cell(self, x, h, c, t):
    f = self.forget_gate(x, h, t)
    i = self.input_gate(x, h, t)
    o = self.output_gate(x, h, t)
    g = torch.tanh(self.cell_candidate(torch.cat([x, h], dim=1)))
    c_ = f * c + i * g + self.beta * self.residual_layer(c)
    s = REC.setdefault(self._name, dict(n=0, above=0, below=0, fmax=-9.0, fmin=9.0, keep=[]))
    s["n"] += f.numel()
    s["above"] += int((f > 1).sum())
    s["below"] += int((f < 0).sum())
    s["fmax"] = max(s["fmax"], float(f.max()))
    s["fmin"] = min(s["fmin"], float(f.min()))
    if REC.get("_keep"):
        s["keep"].append(f.detach().double().cpu())
    return o * torch.tanh(c_), c_


def cellpath(runs, out, data_dir):
    rows = []
    for h in config.HORIZONS:
        for site in config.SITES:
            sd = torch.load(os.path.join(runs, f"best_{PROPOSED}_site{site}_h{h}.pth"),
                            map_location="cpu", weights_only=True)
            for l in range(2):
                beta = float(sd[f"lstm.cells.{l}.beta"])
                s = float(torch.linalg.matrix_norm(sd[f"lstm.cells.{l}.residual_layer.weight"].double(), ord=2))
                rows.append(dict(site=site, horizon=h, layer=l + 1, beta=beta, norm_Wr=s, gain=abs(beta) * s))
    pd.DataFrame(rows).to_csv(os.path.join(out, "cellpath_scalars.csv"), index=False)
    orig = wr.ResidualLSTMCell.forward
    wr.ResidualLSTMCell.forward = recording_cell
    gates_rows, jac = [], []
    rng = np.random.default_rng(0)
    try:
        for site in config.SITES:
            X, y, persist, t, parts, cols = build_samples(site, 1, data_dir)
            model, _ = load(PROPOSED, site, 1, X.shape[2], runs)
            for l, cell in enumerate(model.lstm.cells):
                cell._name = f"L{l + 1}"
            REC.clear()
            Xte = X[parts["te"]]
            predict(model, Xte)
            for l in (1, 2):
                s = REC[f"L{l}"]
                gates_rows.append(dict(site=site, layer=l, share_above_1=s["above"] / s["n"],
                                       share_below_0=s["below"] / s["n"], f_max=s["fmax"], f_min=s["fmin"]))
            idx = np.sort(rng.choice(len(Xte), size=min(256, len(Xte)), replace=False))
            REC.clear()
            REC["_keep"] = True
            predict(model, Xte[idx])
            for l, cell in enumerate(model.lstm.cells):
                F = torch.stack(REC[f"L{l + 1}"]["keep"], dim=1)       # (B, T, h)
                bWr = float(cell.beta.detach()) * cell.residual_layer.weight.detach().double().cpu()
                T = F.shape[1]
                for k in SPANS:
                    nr, nd = [], []
                    for b in range(F.shape[0]):
                        P = torch.eye(F.shape[2], dtype=torch.float64)
                        D = torch.ones(F.shape[2], dtype=torch.float64)
                        for tt in range(T - k, T):
                            P = (torch.diag(F[b, tt]) + bWr) @ P
                            D = F[b, tt] * D
                        nr.append(float(torch.linalg.matrix_norm(P, ord=2)))
                        nd.append(float(D.abs().max()))
                    jac.append(dict(site=site, layer=l + 1, steps=k,
                                    median_with_residual=np.median(nr),
                                    median_without_residual=np.median(nd)))
            print(f"cellpath: site {site} done", flush=True)
    finally:
        wr.ResidualLSTMCell.forward = orig
    pd.DataFrame(gates_rows).to_csv(os.path.join(out, "cellpath_gates.csv"), index=False)
    pd.DataFrame(jac).to_csv(os.path.join(out, "cellpath_jacobian.csv"), index=False)


# ---- robustness ----------------------------------------------------------------------------
def robustness(runs, out, data_dir):
    rows = []
    for site in config.SITES:
        X, y, persist, t, parts, cols = build_samples(site, 1, data_dir)
        Xte, yte = X[parts["te"]], y[parts["te"]]
        rng = np.random.default_rng(42 + site)
        masks = {p: rng.random(Xte.shape) < p for p in LEVELS}
        for name, (ctor, univariate) in MODELS.items():
            model, _ = load(name, site, 1, 1 if univariate else X.shape[2], runs)
            for p in LEVELS:
                Xc = Xte.copy()
                Xc[masks[p]] = 0.0
                if univariate:
                    Xc = Xc[:, :, :1]
                pred = predict(model, Xc)
                rows.append(dict(site=site, model=name, corruption=p,
                                 RMSE=float(np.sqrt(np.mean((yte - pred) ** 2)))))
        print(f"robustness: site {site} done", flush=True)
    rob = pd.DataFrame(rows)
    rob.to_csv(os.path.join(out, "robustness.csv"), index=False)
    print(rob.pivot_table(index="model", columns="corruption", values="RMSE").round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", default=["scalars", "gates", "cellpath", "robustness"],
                    choices=["scalars", "gates", "cellpath", "robustness"])
    ap.add_argument("--runs", default=str(config.RUNS_DIR / "main"), help="folder with the checkpoints")
    ap.add_argument("--out", default=None, help="output folder (default: the --runs folder)")
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    args = ap.parse_args()
    out = args.out or args.runs
    os.makedirs(out, exist_ok=True)
    if "scalars" in args.what:
        scalars(args.runs, out)
    if "gates" in args.what:
        gates(args.runs, out, args.data_dir)
    if "cellpath" in args.what:
        cellpath(args.runs, out, args.data_dir)
    if "robustness" in args.what:
        robustness(args.runs, out, args.data_dir)


if __name__ == "__main__":
    main()
