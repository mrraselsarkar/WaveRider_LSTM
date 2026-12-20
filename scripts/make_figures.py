"""Figures of the paper, drawn from the result files.

  timeseries  Figure 3: forecasts of WaveRider LSTM and the Transformer on two test days per site
  boxplots    Figure 4: absolute errors of the daytime test samples
  skill       Figure 5: skill score against persistence per site
  wavegate    Figure 6: learned mixing weights and the share of the wave term in the gates
  scatter     additional figure, not in the paper: predicted versus measured power

    python scripts/make_figures.py                                # all figures
    python scripts/make_figures.py --figures skill wavegate       # from the CSV files alone
Figures 3 and 4 and the scatter figure need the predictions written by scripts/train.py (runs/main); Figures 5
and 6 are drawn from the CSV files in results/main. Each figure is drawn at its printed size
(7.0 in for a full-width figure, 3.43 in for half width) and saved as PDF and PNG.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from waverider import config
from waverider.models import MODELS as REGISTRY

PRED = str(config.RUNS_DIR / "main")
RES = str(config.RESULTS_DIR / "main")
FIG = str(config.OUTPUT_DIR / "figures")

MODELS = list(REGISTRY)                                    # proposed model last
REF = 'Transformer'      # strongest baseline at both horizons, compared in the time series
NAME = {m: m for m in MODELS}
NAME['WaveRiderLSTM'] = 'WaveRider LSTM'
CAP = {1: '50 MW', 2: '130 MW', 3: '30 MW', 4: '130 MW', 5: '110 MW', 6: '35 MW',
       7: '30 MW', 8: '30 MW'}
RED, BLUE, ORANGE, GREY = '#d62728', '#1f77b4', '#ff7f0e', '#595959'
RED_FILL, GREY_FILL = '#f4b0b0', '#e3e3e3'
# One font (Times New Roman, symbols included) at 8 pt and black text in every figure.
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
    'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold',
    'font.size': 8, 'axes.titlesize': 9,
    'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'text.color': 'black', 'axes.titlecolor': 'black', 'legend.labelcolor': 'black',
    'xtick.labelcolor': 'black', 'ytick.labelcolor': 'black',
    'axes.linewidth': 0.8, 'axes.edgecolor': 'black', 'axes.labelcolor': 'black',
    'axes.spines.top': True, 'axes.spines.right': True,
    'axes.grid': True, 'grid.linestyle': '--', 'grid.color': '#b0b0b0', 'grid.linewidth': 0.5,
    'grid.alpha': 0.7, 'axes.axisbelow': True,
    'xtick.color': 'black', 'ytick.color': 'black', 'xtick.direction': 'out',
    'ytick.direction': 'out', 'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'axes.titlelocation': 'center', 'axes.titlepad': 4,
    'legend.frameon': True, 'legend.fancybox': True, 'legend.framealpha': 0.9,
    'legend.edgecolor': '#8c8c8c', 'legend.borderpad': 0.3,
    'savefig.dpi': 600, 'savefig.bbox': 'standard', 'pdf.fonttype': 42,
    'lines.solid_capstyle': 'round',
})


def save(fig, stem):
    """Save at the exact figure size and report any drawing that falls outside the page."""
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    if tb.x0 < -0.01 or tb.y0 < -0.01 or tb.x1 > w + 0.01 or tb.y1 > h + 0.01:
        print(f"  WARNING {stem}: drawing exceeds the page: x {tb.x0:.2f}-{tb.x1:.2f} of {w:.2f}, "
              f"y {tb.y0:.2f}-{tb.y1:.2f} of {h:.2f}")
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"))
    plt.close(fig)
    print("saved", stem, f"{w:.2f} x {h:.2f} in")


def load(m, s, h):
    return np.load(os.path.join(PRED, f"pred_{m}_site{s}_h{h}.npy"))


def truth(s, h):
    y = np.load(os.path.join(PRED, f"true_site{s}_h{h}.npy"))
    t = pd.to_datetime(np.load(os.path.join(PRED, f"time_site{s}_h{h}.npy"), allow_pickle=True))
    p = np.load(os.path.join(PRED, f"persist_site{s}_h{h}.npy"))
    return y, t, p


def model_style(m):
    """Box and marker colours: WaveRider LSTM in red, every baseline in grey."""
    return (RED_FILL, RED) if m == 'WaveRiderLSTM' else (GREY_FILL, 'black')


# ---- predicted vs actual on two consecutive test days, 15 minutes ahead -----------------
def timeseries():
    # Eight panels in a 4 x 2 grid fill one page with the caption, as in the earlier version
    # of the figure. Each panel is half the text width, with fixed margins so that the axes
    # line up across panels; the panel title replaces the LaTeX subcaption. All eight panels
    # share the same axes (user request, 2026-11-13): time in hours from midnight of the first
    # day, the same power range and the same residual range; the dates go into the title.
    panels = []
    for s in range(1, 9):
        y, t, _ = truth(s, 1)
        wr, xl = load('WaveRiderLSTM', s, 1), load(REF, s, 1)
        df = pd.DataFrame(dict(y=y), index=t)
        day = df.index.normalize()
        full = df.groupby(day).y.agg(['size', lambda v: np.abs(np.diff(v)).sum()])
        full.columns = ['n', 'var']
        full = full[full.n == 96]
        pairs = [d for d in full.index if d + pd.Timedelta(days=1) in full.index]
        ranked = full.loc[pairs].sort_values('var')
        d0 = ranked.index[len(ranked) // 2]                   # median-variability day
        sel = (day >= d0) & (day <= d0 + pd.Timedelta(days=1))
        hours = np.asarray((t[sel] - d0) / pd.Timedelta(hours=1), dtype=float)
        panels.append((s, d0, hours, y[sel], xl[sel], wr[sel]))
    top = max(1.0, max(float(np.nanmax(p[3])) for p in panels)) * 1.32
    rlim = max(float(np.nanmax(np.abs(p[3] - p[5]))) for p in panels) * 1.1
    for k, (s, d0, hours, y, xl, wr) in enumerate(panels):
        d1 = d0 + pd.Timedelta(days=1)
        dates = (f"{d0.day}–{d1.day} {d1:%b}" if d0.month == d1.month
                 else f"{d0.day} {d0:%b}–{d1.day} {d1:%b}")
        fig, (a, b) = plt.subplots(2, 1, figsize=(3.43, 2.0), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.1))
        fig.subplots_adjust(left=0.155, right=0.93, top=0.885, bottom=0.185)
        a.plot(hours, y, color='black', lw=1.0, label='Actual')
        a.plot(hours, xl, color=BLUE, lw=0.8, ls='-.', label=REF)
        a.plot(hours, wr, color=RED, lw=0.9, ls='--', label='WaveRider LSTM')
        a.set_title(f"({'abcdefgh'[k]}) Site {s} ({CAP[s]}), {dates}")
        a.set_ylabel('Normalized Power')
        a.set_ylim(-0.04, top)
        a.yaxis.set_major_locator(plt.MultipleLocator(0.5))
        a.legend(loc='upper center', ncol=3, handlelength=1.6, columnspacing=1.0,
                 handletextpad=0.4, borderaxespad=0.3)
        b.fill_between(hours, 0, y - wr, color=RED, alpha=0.35, lw=0)
        b.axhline(0, color='black', lw=0.8)
        b.set_ylim(-rlim, rlim)
        b.yaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
        b.set_ylabel('Residual')
        b.set_xlabel('Time (h)')
        b.set_xlim(0, 48)
        b.xaxis.set_major_locator(plt.MultipleLocator(6))
        fig.align_ylabels([a, b])
        save(fig, f"fig3_timeseries_site{s}")
    print(f"  shared limits: power up to {top:.2f}, residual +-{rlim:.3f}")


# ---- absolute daytime errors, pooled over the eight sites ---------------------------------
def boxplots():
    # Both horizons share one error axis, so the panels can be compared directly.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), layout='constrained', sharey=True)
    for ax, h, title in zip(axes, (1, 4), ('(a) 15-Minute Horizon', '(b) 1-Hour Horizon')):
        data = []
        for m in MODELS:
            e = []
            for s in range(1, 9):
                y, _, _ = truth(s, h)
                day = y > 0.01
                e.append(np.abs(y - load(m, s, h))[day])
            data.append(np.concatenate(e))
        bp = ax.boxplot(data, showfliers=False, widths=0.6, patch_artist=True,
                        medianprops=dict(color='black', lw=1.0),
                        whiskerprops=dict(color='black', lw=0.7),
                        capprops=dict(color='black', lw=0.7))
        for i, box in enumerate(bp['boxes']):
            face, edge = model_style(MODELS[i])
            box.set(facecolor=face, edgecolor=edge, lw=0.9 if edge == RED else 0.7)
        ax.set_xticks(range(1, len(MODELS) + 1))
        ax.set_xticklabels([NAME[m] for m in MODELS], rotation=45, ha='right',
                           rotation_mode='anchor')
        if h == 1:
            ax.set_ylabel('Absolute Error (Normalized)')
        ax.set_title(title)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylim(bottom=-0.012)        # lower whisker caps at zero stay visible above the axis
    save(fig, "fig4_error_boxplots")


# ---- skill score per site (Figure 5) ------------------------------------------------
def skill_sites():
    """At each site: the nine other baselines as grey dots, the strongest baseline (REF) as a
    blue square and WaveRider LSTM as a red diamond, in three adjacent columns. Both horizons
    share the same axes; the line at S = 0 marks persistence."""
    df = pd.read_csv(os.path.join(RES, "metrics.csv"))
    others = [m for m in MODELS if m not in (REF, 'WaveRiderLSTM')]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout='constrained', sharey=True)
    for ax, h, title in zip(axes, (1, 4), ('(a) 15-Minute Horizon', '(b) 1-Hour Horizon')):
        piv = df[df.horizon == h].pivot(index='model', columns='site', values='SkillScore')
        sites = np.arange(1, 9)
        for k, m in enumerate(others):
            ax.scatter(sites - 0.2, piv.loc[m, sites], s=12, marker='o', facecolor='#9e9e9e',
                       edgecolor='none', zorder=3, label='Other Baselines' if k == 0 else None)
        ax.scatter(sites, piv.loc[REF, sites], s=24, marker='s', facecolor=BLUE,
                   edgecolor='black', lw=0.4, zorder=4, label=REF)
        ax.scatter(sites + 0.2, piv.loc['WaveRiderLSTM', sites], s=30, marker='D', facecolor=RED,
                   edgecolor='black', lw=0.4, zorder=5, label='WaveRider LSTM')
        ax.axhline(0, color='black', lw=0.8, zorder=2)
        ax.set_xticks(sites)
        ax.set_xlim(0.5, 8.5)
        ax.set_ylim(-0.08, 0.92)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax.grid(axis='x', visible=False)
        ax.set_xlabel('Site')
        ax.set_title(title)
        if h == 1:
            ax.set_ylabel('Skill Score $S$')
            ax.legend(loc='upper left', ncol=1, handletextpad=0.3, borderaxespad=0.4)
    save(fig, "fig5_skill_score")


# ---- supplement: predicted vs actual for every model, 15 minutes ahead ---------------------
def scatter():
    fig, axes = plt.subplots(3, 4, figsize=(7.16, 4.6), sharex=True, sharey=True,
                             layout='constrained')
    y = np.concatenate([truth(s, 1)[0] for s in range(1, 9)])
    for ax, m in zip(axes.ravel(), MODELS):
        p = np.concatenate([load(m, s, 1) for s in range(1, 9)])
        ax.scatter(y, p, s=0.6, color=RED if m == 'WaveRiderLSTM' else GREY,
                   alpha=0.06, lw=0, rasterized=True)
        ax.plot([0, 1], [0, 1], '--', color='black', lw=0.8)
        ax.set_title(NAME[m], fontweight='bold' if m == 'WaveRiderLSTM' else 'normal')
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    for ax in axes.ravel()[len(MODELS):]:          # 11 models in a 3 x 4 grid: hide the spare
        ax.set_visible(False)
        above = axes.ravel()[list(axes.ravel()).index(ax) - 4]
        above.tick_params(labelbottom=True)
        above.set_xlabel('Measured')
    for ax in axes[-1][:len(MODELS) - 8]:
        ax.set_xlabel('Measured')
    for ax in axes[:, 0]:
        ax.set_ylabel('Predicted')
    save(fig, "fig_extra_scatter")


# ---- learned WaveGate behaviour (analyze_seq.py outputs) -----------------------------------
def wavegate():
    sc = pd.read_csv(os.path.join(RES, "learned_scalars.csv"))
    act = pd.read_csv(os.path.join(RES, "wavegate_activity.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), layout='constrained')
    # (a) learned mixing weights relative to their starting values
    ax = axes[0]
    cols = [(f"alpha_L{l}_{g}_gate", fr"$\alpha$ L{l} {g[0].upper()}", 0.3)
            for l in (1, 2) for g in ('forget', 'input', 'output')]
    cols += [(f"beta_L{l}", fr"$\beta$ L{l}", 0.1) for l in (1, 2)] + [("gamma", r"$\gamma$", 0.2)]
    for i, (c, lab, init) in enumerate(cols):
        for h, mk, col in ((1, 'o', BLUE), (4, 's', ORANGE)):
            v = sc.loc[sc.horizon == h, c].values / init
            ax.scatter(np.full(len(v), i) + (-0.15 if h == 1 else 0.15), v, s=12, marker=mk,
                       facecolor=col, edgecolor='black', lw=0.3, alpha=0.9,
                       label=('15 min' if h == 1 else '1 h') if i == 0 else None)
    ax.axhline(1, color='black', lw=0.8, ls='--')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], rotation=45, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Learned / Initial Value')
    ax.set_title('(a) Mixing Weights')
    ax.legend(loc='best', handletextpad=0.2)
    ax.grid(axis='x', visible=False)
    # (b) share of the wave term in each gate, mean over the eight sites
    ax = axes[1]
    g = act.groupby('gate').wave_share.agg(['mean', 'min', 'max'])
    order = [f"L{l}_{n}_gate" for l in (1, 2) for n in ('forget', 'input', 'output')]
    g = g.loc[order]
    x = np.arange(len(order))
    ax.bar(x, g['mean'] * 100, width=0.6, color=RED_FILL, edgecolor=RED, lw=0.9)
    ax.errorbar(x, g['mean'] * 100, yerr=[(g['mean'] - g['min']) * 100, (g['max'] - g['mean']) * 100],
                fmt='none', ecolor='black', elinewidth=0.8, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{o[1]} {o.split('_')[1].capitalize()}" for o in order],
                       rotation=45, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Wave Share of Gate Value (%)')
    ax.set_title('(b) Wave Term in the Gates')
    ax.grid(axis='x', visible=False)
    # The hour-of-day profile (wavegate_hourly.csv) changes by about 1% in amplitude and is
    # reported in the text; a min-max indexed plot would exaggerate it.
    save(fig, "fig6_wave_gates")


def main():
    global PRED, RES, FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(config.RESULTS_DIR / "main"),
                    help="folder with metrics.csv, learned_scalars.csv and wavegate_activity.csv")
    ap.add_argument("--predictions", default=str(config.RUNS_DIR / "main"),
                    help="folder with the pred_/true_/time_ arrays written by scripts/train.py")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR / "figures"))
    ap.add_argument("--figures", nargs="+", default=["timeseries", "boxplots", "skill", "wavegate", "scatter"],
                    choices=["timeseries", "boxplots", "skill", "wavegate", "scatter"])
    args = ap.parse_args()
    PRED, RES, FIG = args.predictions, args.results, args.out
    os.makedirs(FIG, exist_ok=True)
    have_pred = os.path.exists(os.path.join(PRED, "true_site1_h1.npy"))
    jobs = dict(timeseries=(timeseries, True), boxplots=(boxplots, True), skill=(skill_sites, False),
                wavegate=(wavegate, False), scatter=(scatter, True))
    for name in args.figures:
        fn, needs_pred = jobs[name]
        if needs_pred and not have_pred:
            print(f"skip {name}: no predictions in {PRED} (run scripts/train.py first)")
            continue
        fn()


if __name__ == "__main__":
    main()
