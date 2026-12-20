"""Main comparison: every model on every site at the 15-minute and 1-hour horizons.

    python scripts/train.py                                   # all 11 models, 8 sites, 2 horizons
    python scripts/train.py --models WaveRiderLSTM Transformer --sites 1 2 --horizons 1

Writes to runs/main/: metrics.csv (one row per model, site and horizon; finished runs are
skipped when the script is restarted), best_<model>_site<s>_h<h>.pth, pred_*.npy,
true_*.npy, persist_*.npy, time_*.npy and history_*.json.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from waverider import config
from waverider.data import build_samples
from waverider.models import MODELS
from waverider.trainer import train_and_evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--sites", nargs="+", type=int, default=list(config.SITES))
    ap.add_argument("--horizons", nargs="+", type=int, default=list(config.HORIZONS),
                    help="forecast horizon in 15-minute steps (1 = 15 min, 4 = 1 h)")
    ap.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--out", default=str(config.RUNS_DIR / "main"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "metrics.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    rows = done.to_dict("records")
    t_all = time.time()
    for h in args.horizons:
        for site in args.sites:
            data = build_samples(site, h, args.data_dir)
            X, y, persist, t, parts, cols = data
            np.save(os.path.join(args.out, f"true_site{site}_h{h}.npy"), y[parts['te']])
            np.save(os.path.join(args.out, f"persist_site{site}_h{h}.npy"), persist[parts['te']])
            np.save(os.path.join(args.out, f"time_site{site}_h{h}.npy"), t[parts['te']])
            for name in args.models:
                if len(done) and ((done.horizon == h) & (done.site == site) & (done.model == name)).any():
                    continue
                ctor, univariate = MODELS[name]
                res = train_and_evaluate(name, ctor, univariate, data, site, h, args.out,
                                         max_epochs=args.max_epochs)
                rows.append(res)
                pd.DataFrame(rows).to_csv(path, index=False)
                print(f"h={h} site {site} {name:14s} RMSE={res['RMSE']:.5f} MAE={res['MAE']:.5f} "
                      f"skill={res['SkillScore']:.3f} epochs={res['best_epoch']}/{res['epochs_run']} "
                      f"[{(time.time() - t_all) / 60:.0f} min]", flush=True)
    print("done:", path)


if __name__ == "__main__":
    main()
