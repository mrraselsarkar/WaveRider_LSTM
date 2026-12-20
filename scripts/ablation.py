"""Leave-one-out ablation of WaveRider LSTM (Table 4 of the paper).

The full model and five variants, each without one component (wave term, time embedding,
residual path, spectral filter, fusion pathways), on Sites 1, 3, 5 and 7 at the
15-minute horizon, with the data and training of the main comparison.

    python scripts/ablation.py
Writes runs/ablation/ablation.csv (finished runs are skipped on restart).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from waverider import config
from waverider.data import build_samples
from waverider.models import WaveRiderAblation, VARIANTS
from waverider.trainer import train_and_evaluate


def key_of(variant):
    return "abl_" + variant.replace("w/o ", "no_").replace(" ", "_")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", type=int, default=[1, 3, 5, 7])
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--out", default=str(config.RUNS_DIR / "ablation"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "ablation.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    rows = done.to_dict("records")
    for site in args.sites:
        data = build_samples(site, args.horizon, args.data_dir)
        for variant, flags in VARIANTS.items():
            key = key_of(variant)
            if len(done) and ((done.site == site) & (done.model == key)).any():
                continue
            ctor = lambda d, f=flags: WaveRiderAblation(d, 128, 1, 2, **f)
            res = train_and_evaluate(key, ctor, False, data, site, args.horizon, args.out, max_epochs=args.max_epochs)
            res["variant"] = variant
            rows.append(res)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"site {site} {variant:20s} RMSE={res['RMSE']:.5f} MAE={res['MAE']:.5f}", flush=True)
    print("done:", path)


if __name__ == "__main__":
    main()
