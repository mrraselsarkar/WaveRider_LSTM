"""Paths, data settings and training hyper-parameters shared by every experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"          # the eight solar Excel files (see data/README.md)
RUNS_DIR = ROOT / "runs"          # checkpoints, predictions and metrics written by the scripts
RESULTS_DIR = ROOT / "results"    # the result files behind the paper (CSV)
OUTPUT_DIR = ROOT / "outputs"     # generated LaTeX tables and figures

# ---- data ----------------------------------------------------------------------------------
SITES = tuple(range(1, 9))
CAPACITY_MW = {1: 50, 2: 130, 3: 30, 4: 130, 5: 110, 6: 35, 7: 30, 8: 30}
SOLAR_FILES = {s: f"Solar station site {s} (Nominal capacity-{c}MW).xlsx"
               for s, c in CAPACITY_MW.items()}
WINDOW = 48                       # input window: 48 steps of 15 min = 12 h
HORIZONS = (1, 4)                 # forecast horizon in steps: 15 min and 1 h
TRAIN_END, VAL_END = 0.7, 0.8     # chronological split: 70 % train, 10 % validation, 20 % test

# ---- training (identical for every model) --------------------------------------------------
BATCH = 512
MAX_EPOCHS = 200
PATIENCE = 6                      # early stopping on the validation loss
LR = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
SEED = 42
