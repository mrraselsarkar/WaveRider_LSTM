"""Repeated-seed ablation of the wave term (Table 5 of the paper).

The full WaveRider LSTM against the variant without the wave term at the 1-hour horizon,
on Sites 1, 3, 5 and 7, with seeds 42, 43 and 44. The primary test, fixed before the runs,
is a paired Wilcoxon signed-rank test on the RMSE of the twelve (site, seed) pairs.

    python scripts/ablation_seeds.py              # train, then print the summary
    python scripts/ablation_seeds.py --summary    # summary of an existing run
Writes runs/ablation_seeds/ablation_seeds.csv (finished runs are skipped on restart).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

from waverider import config
from waverider.data import build_samples
from waverider.models import WaveRiderAblation
from waverider.trainer import train_and_evaluate

VARIANTS = {"full model": {}, "w/o wave term": dict(wave=False)}


def summary(path):
    a = pd.read_csv(path)
    for met in ("RMSE", "MAE"):
        p = a.pivot_table(index=["site", "seed"], columns="variant", values=met).dropna()
        d = 100 * (p["full model"] / p["w/o wave term"] - 1)
        print(f"\n== {met}: {len(p)} (site, seed) pairs")
        print(a.groupby(["site", "variant"])[met].agg(["mean", "std"]).unstack("variant").round(5).to_string())
        print(f"full vs no wave term: mean difference {d.mean():+.2f}%, full model better on "
              f"{(d < 0).sum()}/{len(d)} pairs")
        if len(p) >= 6:
            print(f"paired Wilcoxon p = {wilcoxon(p['full model'], p['w/o wave term']).pvalue:.4f}, "
                  f"paired t p = {ttest_rel(p['full model'], p['w/o wave term']).pvalue:.4f}")
        cv = a[a.variant == "full model"].groupby("site")[met].agg(lambda v: 100 * v.std() / v.mean())
        print("seed-to-seed coefficient of variation of the full model (%):", cv.round(2).to_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", type=int, default=[1, 3, 5, 7])
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--out", default=str(config.RUNS_DIR / "ablation_seeds"))
    ap.add_argument("--summary", action="store_true", help="print the summary of an existing run")
    args = ap.parse_args()

    path = os.path.join(args.out, "ablation_seeds.csv")
    if not args.summary:
        os.makedirs(args.out, exist_ok=True)
        done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        rows = done.to_dict("records")
        data = {}
        for seed in args.seeds:
            for site in args.sites:
                for variant, flags in VARIANTS.items():
                    key = "abs_" + variant.replace("w/o ", "no_").replace(" ", "_") + f"_seed{seed}"
                    if len(done) and ((done.site == site) & (done.model == key)).any():
                        continue
                    if site not in data:
                        data[site] = build_samples(site, args.horizon, args.data_dir)
                    ctor = lambda d, f=flags: WaveRiderAblation(d, 128, 1, 2, **f)
                    res = train_and_evaluate(key, ctor, False, data[site], site, args.horizon,
                                             args.out, seed=seed, max_epochs=args.max_epochs)
                    res.update(variant=variant, seed=seed)
                    rows.append(res)
                    pd.DataFrame(rows).to_csv(path, index=False)
                    print(f"seed {seed} site {site} {variant:14s} RMSE={res['RMSE']:.5f}", flush=True)
    summary(path)


if __name__ == "__main__":
    main()
