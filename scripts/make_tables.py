"""LaTeX tables of the paper, generated from the result files.

  tab_mean.tex            Table 1: mean errors over the eight sites, with Wilcoxon markers
  tab_sites_h1.tex        Table 2: per-site RMSE, MAE and R^2 at 15 minutes
  tab_sites_h4.tex        Table 3: per-site RMSE, MAE and R^2 at 1 hour
  tab_ablation.tex        Table 4: leave-one-out ablation at 15 minutes
  tab_ablation_seeds.tex  Table 5: the wave term at 1 hour over three seeds
  tab_robust.tex          Table 6: input corruption
  tab_eff.tex             Table 7: model size and cost

    python scripts/make_tables.py                     # from the paper's results/
    python scripts/make_tables.py --results runs      # from your own runs
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from waverider import config
from waverider.models import MODELS as REGISTRY, PROPOSED as P

RES = str(config.RESULTS_DIR)
TAB = str(config.OUTPUT_DIR / "tables")
MODELS = list(REGISTRY)                                    # proposed model last
NAME = {m: m for m in MODELS}
NAME[P] = 'WaveRider LSTM'
CAP = ['50', '130', '30', '130', '110', '35', '30', '30']


def fmt(v, d=4):
    s = f"{v:.{d}f}"
    return s.replace("-", "$-$")


def mark(vals, lower=True):
    """Index of the best baseline value (the proposed model is excluded)."""
    base = {m: v for m, v in vals.items() if m != P}
    return (min if lower else max)(base, key=base.get)


def write(name, body):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as fh:
        fh.write(body)
    print("wrote", name)


def row(m, cells):
    line = " & ".join([NAME[m]] + cells) + r" \\"
    if m == P:
        line = r"\midrule" + "\n" + " & ".join([r"\textbf{" + NAME[m] + "}"] +
                                              [r"\textbf{" + c + "}" for c in cells]) + r" \\"
    return line


def mean_table(df):
    cols, stars = {}, {}
    for h in (1, 4):
        g = df[df.horizon == h]
        mean = g.groupby("model")[["RMSE", "MAE", "R2", "SkillScore"]].mean()
        rmse = g.pivot(index="site", columns="model", values="RMSE")
        mae = g.pivot(index="site", columns="model", values="MAE")
        mean["rank"] = rmse.rank(axis=1).mean()
        cols[h] = mean
        stars[h] = {m: (wilcoxon(rmse[P], rmse[m]).pvalue < 0.05,
                        wilcoxon(mae[P], mae[m]).pvalue < 0.05) for m in MODELS if m != P}
    lines = [r"\begin{tabular}{l*{5}{c}*{5}{c}}", r"\toprule",
             r"\multirow{2}{*}{Model} & \multicolumn{5}{c}{15 min} & \multicolumn{5}{c}{1 h} \\",
             r"\cmidrule(lr){2-6} \cmidrule(lr){7-11}",
             r" & RMSE & MAE & $R^2$ & $S$ & Rank & RMSE & MAE & $R^2$ & $S$ & Rank \\", r"\midrule"]
    best = {(h, c): mark(cols[h][c].to_dict(), lower=c in ("RMSE", "MAE", "rank"))
            for h in (1, 4) for c in ("RMSE", "MAE", "R2", "SkillScore", "rank")}
    for m in MODELS:
        cells = []
        for h in (1, 4):
            for c, d in (("RMSE", 4), ("MAE", 4), ("R2", 4), ("SkillScore", 3), ("rank", 2)):
                s = fmt(cols[h].loc[m, c], d)
                if m != P and best[(h, c)] == m:
                    s = r"\underline{" + s + "}"
                if m != P and c == "RMSE" and stars[h][m][0]:
                    s += r"\textsuperscript{$\ast$}"
                if m != P and c == "MAE" and stars[h][m][1]:
                    s += r"\textsuperscript{$\dagger$}"
                cells.append(s)
        lines.append(row(m, cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_mean.tex", "\n".join(lines) + "\n")
    return cols


def site_table(df, h, name, panels=False):
    # panels=False: all eight sites in one row of 24 columns (Tables 2 and 3, set sideways).
    # panels=True: two stacked panels, Sites 1-4 and Sites 5-8 (an upright alternative).
    g = df[df.horizon == h]
    piv = {c: g.pivot(index="model", columns="site", values=c) for c in ("RMSE", "MAE", "R2")}
    best = {(s, c): mark(piv[c][s].to_dict(), lower=c != "R2") for s in range(1, 9)
            for c in ("RMSE", "MAE", "R2")}
    groups = ((1, 2, 3, 4), (5, 6, 7, 8)) if panels else (tuple(range(1, 9)),)
    lines = [r"\begin{tabular}{l" + "c" * (3 * len(groups[0])) + "}", r"\toprule"]
    for half, sites in enumerate(groups):
        if half:
            lines.append(r"\midrule[\heavyrulewidth]")
        head = " & ".join(rf"\multicolumn{{3}}{{c}}{{Site {s} ({CAP[s - 1]}\,MW)}}" for s in sites)
        rules = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(sites)))
        lines += [r"\multirow{2}{*}{Model} & " + head + r" \\", rules,
                  " & " + " & ".join(["RMSE & MAE & $R^2$"] * len(sites)) + r" \\", r"\midrule"]
        for m in MODELS:
            cells = []
            for s in sites:
                for c in ("RMSE", "MAE", "R2"):
                    v = fmt(piv[c].loc[m, s])
                    cells.append(r"\underline{" + v + "}" if m != P and best[(s, c)] == m else v)
            lines.append(row(m, cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(name, "\n".join(lines) + "\n")


def ablation_table():
    path = os.path.join(RES, "ablation", "ablation.csv")
    if not os.path.exists(path):
        return
    a = pd.read_csv(path)
    order = ["w/o wave term", "w/o time embedding", "w/o residual path", "w/o spectral filter",
             "w/o fusion pathways", "full model"]
    sites = sorted(a.site.unique())
    rm = a.pivot(index="variant", columns="site", values="RMSE")
    ma = a.pivot(index="variant", columns="site", values="MAE")
    full = rm.loc["full model"].mean()
    par = a.groupby("variant").params.mean() / 1000
    lines = [r"\begin{tabular}{l" + "c" * (len(sites) + 4) + "}", r"\toprule",
             r"Variant & Parameters ($10^3$) & " + " & ".join(f"Site {s}" for s in sites) +
             r" & Mean RMSE & Mean MAE & $\Delta$RMSE (\%) \\", r"\midrule"]
    for v in order:
        if v not in rm.index:
            continue
        cells = [f"{par[v]:,.0f}".replace(",", "{,}")] + \
                [fmt(rm.loc[v, s]) for s in sites] + [fmt(rm.loc[v].mean()), fmt(ma.loc[v].mean()),
                 fmt(100 * (rm.loc[v].mean() - full) / full, 2) if v != "full model" else "--"]
        label = v.replace("w/o", "Without").replace("full model", "Full WaveRider LSTM")
        if v == "full model":
            lines.append(r"\midrule")
            lines.append(" & ".join([r"\textbf{" + label + "}"] + [r"\textbf{" + c + "}" for c in cells]) + r" \\")
        else:
            lines.append(" & ".join([label] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_ablation.tex", "\n".join(lines) + "\n")


def ablation_seeds_table():
    """Full model against the variant without the wave term, 1 h, three seeds (Table 5)."""
    path = os.path.join(RES, "ablation_seeds", "ablation_seeds.csv")
    if not os.path.exists(path):
        return
    a = pd.read_csv(path)
    assert len(a) == 24 and a.groupby(["variant", "site"]).size().eq(3).all()
    sites = sorted(a.site.unique())
    g = a.groupby(["variant", "site"]).RMSE
    mu, sd = g.mean(), g.std()
    lines = [r"\begin{tabular}{l" + "c" * (len(sites) + 2) + "}", r"\toprule",
             r"Variant & " + " & ".join(f"Site {s}" for s in sites) + r" & Mean RMSE & Mean MAE \\",
             r"\midrule"]
    for v in ["w/o wave term", "full model"]:
        cells = [fmt(mu[v, s]) + r" $\pm$ " + fmt(sd[v, s]) for s in sites] + \
                [fmt(a[a.variant == v].RMSE.mean()), fmt(a[a.variant == v].MAE.mean())]
        label = v.replace("w/o", "Without").replace("full model", "Full WaveRider LSTM")
        if v == "full model":
            lines.append(" & ".join([r"\textbf{" + label + "}"] +
                                    [r"\textbf{" + c + "}" for c in cells]) + r" \\")
        else:
            lines.append(" & ".join([label] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_ablation_seeds.tex", "\n".join(lines) + "\n")


def robust_table():
    path = os.path.join(RES, "main", "robustness.csv")
    if not os.path.exists(path):
        return
    rob = pd.read_csv(path)
    rob = rob[rob.model.isin(MODELS)]
    piv = rob.pivot_table(index="model", columns="corruption", values="RMSE")
    piv["deg"] = 100 * (piv[0.3] / piv[0.0] - 1)
    levels = [0.1, 0.2, 0.3]  # the clean-input RMSE is in tab_mean.tex and is not repeated
    best = {c: mark(piv[c].to_dict()) for c in levels + ["deg"]}
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & 10\% & 20\% & 30\% & Increase at 30\% (\%) \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for c in levels + ["deg"]:
            v = fmt(piv.loc[m, c], 4 if c != "deg" else 1)
            cells.append(r"\underline{" + v + "}" if m != P and best[c] == m else v)
        lines.append(row(m, cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_robust.tex", "\n".join(lines) + "\n")


def eff_table(df):
    path = os.path.join(RES, "main", "timing.csv")
    if not os.path.exists(path):
        return
    t = pd.read_csv(path).set_index("model")
    ep = df.groupby("model").epochs_run.mean()
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & Parameters & Epoch (s) & Mean Epochs & Inference (ms per $10^3$ windows) & Peak Memory (MB) \\",
             r"\midrule"]
    for m in MODELS:
        cells = [f"{int(t.loc[m, 'params']):,}".replace(",", "{,}"), fmt(t.loc[m, "epoch_s"], 2),
                 fmt(ep[m], 1), fmt(t.loc[m, "infer_ms_per_1000"], 2),
                 f"{t.loc[m, 'peak_mem_MB']:,.0f}".replace(",", "{,}")]
        lines.append(row(m, cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_eff.tex", "\n".join(lines) + "\n")


def main():
    global RES, TAB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(config.RESULTS_DIR),
                    help="folder with main/, ablation/ and ablation_seeds/ (results or runs)")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR / "tables"))
    args = ap.parse_args()
    RES, TAB = args.results, args.out
    os.makedirs(TAB, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "main", "metrics.csv"))
    df = df[df.model.isin(MODELS)]
    assert df.groupby(["horizon", "model"]).size().eq(8).all(), "every model needs all eight sites"
    mean_table(df)
    site_table(df, 1, "tab_sites_h1.tex")                 # Table 2
    site_table(df, 4, "tab_sites_h4.tex")                 # Table 3
    ablation_table()                                      # Table 4
    ablation_seeds_table()                                # Table 5
    robust_table()                                        # Table 6
    eff_table(df)                                         # Table 7


if __name__ == "__main__":
    main()
