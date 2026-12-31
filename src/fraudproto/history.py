import numpy as np
import pandas as pd

from .data import AMOUNT, TIME

KEY_COLS = ["card1", "card2", "card3", "card5", "card6", "addr1"]
WINDOWS = {"1h": 3600, "24h": 86400, "7d": 7 * 86400}
HISTORY_COLS = (
    [f"h_cnt_{w}" for w in WINDOWS]
    + ["h_amt_24h", "h_n_prev", "h_secs_prev", "h_amt_ratio"]
)


def card_key(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in KEY_COLS if c in df.columns]
    return df.groupby(cols, dropna=False, sort=False).ngroup().to_numpy()


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    key = card_key(df)
    t = df[TIME].to_numpy(dtype=np.float64)
    amt = df[AMOUNT].to_numpy(dtype=np.float64)
    order = np.lexsort((np.arange(len(df)), t, key))
    k, ts, a = key[order], t[order], amt[order]

    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    group_start = np.repeat(starts, np.diff(np.r_[starts, len(k)]))
    pos = np.arange(len(k))
    n_prev = pos - group_start

    csum = np.r_[0.0, np.cumsum(a)]
    out = {}
    offset = ts.max() + max(WINDOWS.values()) + 1
    shifted = ts + k * offset
    for name, w in WINDOWS.items():
        lo = np.maximum(np.searchsorted(shifted, shifted - w, side="left"), group_start)
        out[f"h_cnt_{name}"] = pos - lo
        if name == "24h":
            out["h_amt_24h"] = csum[pos] - csum[lo]

    prev_sum = csum[pos] - csum[group_start]
    with np.errstate(divide="ignore", invalid="ignore"):
        prev_mean = np.where(n_prev > 0, prev_sum / np.maximum(n_prev, 1), np.nan)
        ratio = a / prev_mean
    secs_prev = np.where(n_prev > 0, ts - np.r_[np.nan, ts[:-1]], np.nan)

    out["h_n_prev"] = n_prev
    out["h_secs_prev"] = secs_prev
    out["h_amt_ratio"] = ratio

    res = df.copy()
    inv = np.empty_like(order)
    inv[order] = pos
    for name, values in out.items():
        res[name] = np.asarray(values, dtype=np.float32)[inv]
    return res
