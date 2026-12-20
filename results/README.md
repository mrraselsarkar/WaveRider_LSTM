# Results behind the paper

These files are the outputs of the scripts for the runs reported in the paper. `python scripts/make_tables.py` rebuilds every table of the paper from them, and `python scripts/make_figures.py --figures skill wavegate` rebuilds Figures 5 and 6. Checkpoints and prediction arrays are not included; `scripts/train.py` writes them to `runs/main/`.

| File | Written by | Content |
|---|---|---|
| `main/metrics.csv` | `train.py` | one row per model, site (1–8) and horizon (1 = 15 min, 4 = 1 h): RMSE, MAE, R², NRMSE, Pearson r, skill score against persistence, MAPE, parameters, epochs, timings |
| `main/timing.csv` | `benchmark_cost.py` | parameters, time per epoch, inference time per 1,000 windows and peak GPU memory on Site 4 at 15 min |
| `main/robustness.csv` | `analyze.py` | RMSE at 15 min with 0, 10, 20 and 30 % of the input entries set to zero |
| `main/learned_scalars.csv` | `analyze.py` | learned α of every gate, β of every cell and γ of the spectral filter |
| `main/wavegate_activity.csv` | `analyze.py` | mean magnitude of the wave term and the sigmoid gate, per gate and site |
| `main/wavegate_hourly.csv` | `analyze.py` | hour-of-day profile of the first-layer input gate at Sites 1 and 6 |
| `main/cellpath_*.csv` | `analyze.py` | residual gain, forget-gate range and cell-path Jacobian norms |
| `ablation/ablation.csv` | `ablation.py` | leave-one-out ablation at 15 min on Sites 1, 3, 5 and 7 |
| `ablation_seeds/ablation_seeds.csv` | `ablation_seeds.py` | full model and the variant without the wave term at 1 h, seeds 42, 43 and 44 |

All errors are on power normalized by the minimum and maximum of each site's training period.
