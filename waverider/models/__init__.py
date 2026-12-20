"""Model registry: name -> (constructor taking the number of input features, univariate).

Univariate models receive the power channel alone; all others receive the full window of
power and on-site weather. The order is the order of the tables in the paper, with the
proposed model last.
"""
from .baselines import (CNNModel, VanillaLSTM, LSTMCNNModel, ICBModel, TCNNModel,
                        TransformerModel, ETSFormerModel, Informer, DLinear, PatchTST)
from .waverider import WaveRiderLSTM
from .ablation import WaveRiderAblation, VARIANTS

MODELS = {
    "CNN":           (lambda d: CNNModel(d), False),
    "LSTM":          (lambda d: VanillaLSTM(d, 128, 1, 2), False),
    "LSTM+CNN":      (lambda d: LSTMCNNModel(d, 128, 1, 2), False),
    "ICBModel":      (lambda d: ICBModel(d), False),
    "TCNN":          (lambda d: TCNNModel(d), False),
    "Transformer":   (lambda d: TransformerModel(d, 64, 1, 2), False),
    "ETSFormer":     (lambda d: ETSFormerModel(d, 64, 1, 2), False),
    "Informer":      (lambda d: Informer(d, 64, 1, 2), False),
    "DLinear":       (lambda d: DLinear(48), True),
    "PatchTST":      (lambda d: PatchTST(48), True),
    "WaveRiderLSTM": (lambda d: WaveRiderLSTM(d, 128, 1, 2), False),
}
PROPOSED = "WaveRiderLSTM"
DISPLAY_NAME = {m: m for m in MODELS}
DISPLAY_NAME[PROPOSED] = "WaveRider LSTM"

__all__ = ["MODELS", "PROPOSED", "DISPLAY_NAME", "WaveRiderLSTM", "WaveRiderAblation", "VARIANTS"]
