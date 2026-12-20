<div align="center">

# WaveRider LSTM: Do Periodic Gates Improve Very-Short-Term Solar Power Forecasting?

**Md Rasel Sarkar · Mst Jesmin Nahar · Md Meftahul Ferdaus · Jihane Ben Slimane · Tarun Kumer Biswas · Sreenatha Anavatti · Shapla Khanam**

Submitted to *International Transactions on Electrical Energy Systems*

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Paper**](#citation) · [**Installation**](#installation) · [**Data**](#data) · [**Reproducing the paper**](#reproducing-the-paper) · [**Citation**](#citation)

</div>

This repository is the official PyTorch implementation of **WaveRider LSTM**, a recurrent forecaster whose gates add a learnable sinusoidal term to the conventional sigmoid gate. It contains the model, the ten baselines, the data pipeline and every experiment of the paper. The scripts regenerate all tables and figures of the paper, and the result files behind them are included.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="WaveRider LSTM architecture">
</p>

## Overview

- **Model.** Each forget, input and output gate is a *WaveGate*: the sigmoid gate plus `α · A ⊙ sin(ω ⊙ t_emb + φ)`, where the amplitude `A`, frequency `ω` and phase `φ` depend on the input and `t_emb` is a learned embedding of the step position. The cells add a residual path to the cell state, a depthwise filter smooths the hidden states, and a head fuses temporal, pattern and trend features.
- **Task.** True forecasts of PV power 15 minutes and 1 hour ahead from 12 hours of past power and on-site weather, on eight stations (30–130 MW) of the Chinese State Grid dataset, against ten baselines trained under identical settings.
- **Findings.**
  - WaveRider LSTM attains the lowest mean RMSE and MAE at both horizons.
  - It lowers the RMSE of all ten baselines by 2.0–8.7 % at 15 minutes and 2.2–28.6 % at 1 hour, with significant differences against nine of the ten in a paired Wilcoxon test over the eight sites.
  - **Negative result on the periodic gates.** In ablations repeated over three seeds, removing the wave term changes the error by less than a change of random seed, and the network without it is as accurate with one third of the parameters.

## Main results

Mean over the eight sites, normalized power (lower is better). Per-site results, significance tests, skill scores and costs are in the paper and in [`results/`](results/).

| Model | RMSE, 15 min | MAE, 15 min | RMSE, 1 h | MAE, 1 h |
|---|:---:|:---:|:---:|:---:|
| CNN | 0.0476 | 0.0258 | 0.0834 | 0.0562 |
| LSTM | 0.0453 | 0.0211 | 0.0740 | 0.0399 |
| LSTM+CNN | 0.0462 | 0.0226 | 0.0762 | 0.0428 |
| ICBModel | 0.0486 | 0.0233 | 0.0965 | 0.0573 |
| TCNN | 0.0473 | 0.0236 | 0.0772 | 0.0437 |
| Transformer | 0.0453 | 0.0213 | 0.0704 | 0.0369 |
| ETSFormer | 0.0454 | 0.0216 | 0.0712 | 0.0376 |
| Informer | 0.0460 | 0.0221 | 0.0714 | 0.0386 |
| DLinear | 0.0476 | 0.0244 | 0.0894 | 0.0596 |
| PatchTST | 0.0476 | 0.0233 | 0.0820 | 0.0440 |
| **WaveRider LSTM (ours)** | **0.0444** | **0.0200** | **0.0689** | **0.0354** |

<p align="center">
  <img src="assets/skill_score.png" width="90%" alt="Skill score against persistence per site">
</p>

## Installation

```bash
git clone https://github.com/mrraselsarkar/WaveRider_LSTM.git
cd WaveRider_LSTM
conda create -n waverider python=3.11 -y
conda activate waverider
pip install -r requirements.txt
```

The code was developed with Python 3.14, PyTorch 2.11 and CUDA 12.8 and runs on CPU or GPU. Figures use Times New Roman when it is installed.

## Data

The experiments use the public State Grid solar dataset of Chen and Xu (2022), available on [figshare](https://doi.org/10.6084/m9.figshare.17304221.v4). Download the eight solar station files and place them in [`data/`](data/); the expected file names are listed in [`data/README.md`](data/README.md). The data are not redistributed in this repository.

## Quick start

```python
import torch
from waverider.models import WaveRiderLSTM

model = WaveRiderLSTM(input_dim=7)        # power + six weather variables
x = torch.randn(32, 48, 7)                # batch of 12-hour windows at 15-minute resolution
y_hat = model(x)                          # (32, 1): normalized power 15 min or 1 h ahead
```

Training and evaluation on one site:

```bash
python scripts/train.py --models WaveRiderLSTM Transformer --sites 1 --horizons 1 4
```

## Reproducing the paper

Every script writes to `runs/` and can be restarted; finished runs are skipped. Times are for one NVIDIA RTX 3080 Laptop GPU.

| Paper | Command | Time |
|---|---|---|
| Tables 1–3; Figures 3–5 | `python scripts/train.py` | ≈ 16 h |
| Table 4 (ablation, 15 min) | `python scripts/ablation.py` | ≈ 7.5 h |
| Table 5 (wave term, 1 h, three seeds) | `python scripts/ablation_seeds.py` | ≈ 6 h |
| Table 7 (cost) | `python scripts/benchmark_cost.py` | ≈ 15 min |
| Table 6, Figure 6, Section 4 measurements | `python scripts/analyze.py` | ≈ 20 min |
| All tables (LaTeX) | `python scripts/make_tables.py --results runs` | seconds |
| All figures (PDF, PNG) | `python scripts/make_figures.py --results runs/main` | ≈ 1 min |

Without retraining, `python scripts/make_tables.py` rebuilds every table of the paper from the included [`results/`](results/), and `python scripts/make_figures.py --figures skill wavegate` rebuilds Figures 5 and 6.

> **Note on reproducibility.** Seeds are fixed, but GPU training is not bit-for-bit repeatable. Repeated runs differ by about 1–3 % in RMSE on a single site (Table 5 of the paper), which is of the same order as the differences between the strongest models.

## Repository structure

```
WaveRider_LSTM/
├── waverider/                  # importable package
│   ├── config.py               # paths, data settings, hyper-parameters
│   ├── data.py                 # windows, targets, chronological split, scaling
│   ├── metrics.py              # RMSE, MAE, R², skill score, ...
│   ├── trainer.py              # training loop with early stopping, evaluation
│   └── models/
│       ├── waverider.py        # WaveGate, ResidualLSTMCell, FrequencyAwareLSTM, WaveRiderLSTM
│       ├── baselines.py        # CNN, LSTM, LSTM+CNN, ICBModel, TCNN, Transformer,
│       │                       # ETSFormer, Informer, DLinear, PatchTST
│       ├── ablation.py         # leave-one-out variants
│       └── __init__.py         # model registry
├── scripts/                    # one script per experiment, plus tables and figures
├── results/                    # result files behind the paper (CSV)
├── data/                       # place the dataset here (see data/README.md)
└── assets/                     # images for this README
```

## Citation

If this code or the findings are useful in your work, please cite:

```bibtex
@article{sarkar2026waverider,
  title   = {WaveRider {LSTM}: Do Periodic Gates Improve Very-Short-Term Solar Power Forecasting?},
  author  = {Sarkar, Md Rasel and Nahar, Mst Jesmin and Ferdaus, Md Meftahul and
             Ben Slimane, Jihane and Biswas, Tarun Kumer and Anavatti, Sreenatha and
             Khanam, Shapla},
  journal = {International Transactions on Electrical Energy Systems},
  year    = {2026},
  note    = {Submitted}
}
```

Please also cite the dataset:

```bibtex
@article{chen2022solar,
  title   = {Solar and wind power data from the {Chinese} {State} {Grid} Renewable Energy Generation Forecasting Competition},
  author  = {Chen, Yongbao and Xu, Junjie},
  journal = {Scientific Data},
  volume  = {9},
  pages   = {577},
  year    = {2022},
  doi     = {10.1038/s41597-022-01696-6}
}
```

## License

The code is released under the [MIT License](LICENSE). The dataset is distributed by its authors under the license stated on its figshare page.
