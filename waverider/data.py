"""Data pipeline: true forecasts from past power and on-site weather.

Per site:
  - the series is placed on a regular 15-minute grid; isolated missing values are
    forward-filled over at most one hour; timestamps absent from the file stay missing,
    and any sample whose window or target touches a missing row is dropped;
  - negative power readings (night-time auxiliary consumption) are set to zero;
  - a sample is the last WINDOW steps of [power, on-site weather] ending at the last
    observed step e, and the target is the power at e + h; nothing measured after e
    enters the input;
  - samples are split chronologically 70/10/20 and min-max scaled with the minimum and
    maximum of the training period alone.
"""
import numpy as np
import pandas as pd

from . import config


def load_site(site, data_dir=config.DATA_DIR):
    """Return the site's data frame on a 15-minute grid and a mask of complete rows."""
    d = pd.read_excel(f"{data_dir}/{config.SOLAR_FILES[site]}")
    tc = next(c for c in d.columns if 'time' in c.lower() or 'date' in c.lower())
    d[tc] = pd.to_datetime(d[tc], errors='coerce')
    d = d.dropna(subset=[tc]).set_index(tc).sort_index()
    d = d[~d.index.duplicated()]
    d.columns = d.columns.str.strip()
    if 'Power (MW)' in d.columns:
        d = d.rename(columns={'Power (MW)': 'Power(MW)'})
    d = d.apply(pd.to_numeric, errors='coerce').ffill(limit=4)
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq='15min'))
    d['Power(MW)'] = d['Power(MW)'].clip(lower=0)
    cols = ['Power(MW)'] + [c for c in d.columns if c != 'Power(MW)']
    d = d[cols]
    return d, d.notna().all(axis=1).values


def build_samples(site, h, data_dir=config.DATA_DIR, window=config.WINDOW):
    """Windows, targets and persistence forecasts of one site at horizon h (in steps).

    Returns X (n, window, features), y (n,), persist (n,), target times (n,),
    the train/validation/test slices and the column names.
    """
    d, valid = load_site(site, data_dir)
    arr = d.values.astype(np.float64)
    n = len(arr)
    ends = np.arange(window - 1, n - h)
    bad = np.concatenate([[0], np.cumsum(~valid)])
    ok = (bad[ends + 1] - bad[ends - window + 1] == 0) & valid[ends + h]
    ends = ends[ok]
    n_s = len(ends)
    n_tr, n_va = int(config.TRAIN_END * n_s), int(config.VAL_END * n_s)
    train_rows = slice(0, ends[n_tr - 1] + h + 1)
    lo = np.nanmin(arr[train_rows], axis=0)
    hi = np.nanmax(arr[train_rows], axis=0)
    scaled = (arr - lo) / np.where(hi > lo, hi - lo, 1.0)
    scaled = np.nan_to_num(scaled)
    X = scaled[ends[:, None] + np.arange(-window + 1, 1)[None, :]].astype(np.float32)
    y = scaled[ends + h, 0].astype(np.float32)
    persist = scaled[ends, 0].astype(np.float32)
    t = d.index[ends + h].values
    parts = dict(tr=slice(0, n_tr), va=slice(n_tr, n_va), te=slice(n_va, n_s))
    return X, y, persist, t, parts, list(d.columns)
