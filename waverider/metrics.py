"""Evaluation metrics on normalized power; the skill score is measured against persistence."""
import numpy as np
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def metrics(y, p, persist):
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    rng = y.max() - y.min()
    mask = y > 1e-6
    return dict(
        RMSE=rmse, MAE=float(mean_absolute_error(y, p)), R2=float(r2_score(y, p)),
        NRMSE=float(rmse / rng) if rng > 0 else np.nan,
        Pearson=float(stats.pearsonr(y, p)[0]), ErrStd=float(np.std(y - p)),
        SkillScore=float(1 - mean_squared_error(y, p) / (mean_squared_error(y, persist) + 1e-12)),
        MAPE=float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100),
        PersistRMSE=float(np.sqrt(mean_squared_error(y, persist))))
