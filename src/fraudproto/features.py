from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from .config import Config
from .data import AMOUNT, ID, TARGET, TIME

CODED_CATS = ["card1", "card2", "card3", "card5", "addr1", "addr2"]
NA = "brak"


@dataclass
class Features:
    tree: pd.DataFrame
    dense: np.ndarray
    dense_names: list[str]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    t = out[TIME].to_numpy(dtype=np.float64)
    hour = (t // 3600) % 24
    dow = (t // 86400) % 7
    out["t_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["t_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["t_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["t_dow_cos"] = np.cos(2 * np.pi * dow / 7)
    amt = out[AMOUNT].to_numpy(dtype=np.float64)
    out["amt_log"] = np.log1p(amt)
    cents = np.round((amt - np.floor(amt)) * 100)
    out["amt_cents"] = cents
    out["amt_round"] = (cents == 0).astype(np.float32)
    if {"P_emaildomain", "R_emaildomain"} <= set(out.columns):
        p, r = out["P_emaildomain"], out["R_emaildomain"]
        out["email_match"] = np.where(p.notna() & r.notna(), (p == r).astype(float), np.nan)
    return out.drop(columns=[AMOUNT])


class FeatureBuilder:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        cfg = self.cfg
        df = engineer(train)
        skip = {ID, TARGET, TIME}
        obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in skip]
        coded = [c for c in CODED_CATS if c in df.columns]

        self.onehot = {}
        self.freq = {}
        for c in obj:
            values = df[c].fillna(NA)
            if values.nunique() <= cfg.max_onehot:
                self.onehot[c] = sorted(values.unique())
            else:
                self.freq[c] = values.value_counts(normalize=True)
        for c in coded:
            self.freq[c] = df[c].astype(object).fillna(NA).value_counts(normalize=True)

        num = [c for c in df.columns if c not in skip and c not in obj and c not in coded]
        missing = df[num].isna().mean()
        nunique = df[num].nunique()
        num = [c for c in num if missing[c] <= cfg.max_missing and nunique[c] > 1]
        self.v_dropped = self._select_v(df, num)
        self.num_cols = [c for c in num if c not in self.v_dropped]

        tree = self._tree(df)
        self.medians = tree.median()
        self.indicators = self._indicator_cols(tree)
        pre = self._dense_pre(tree)
        self.binary = [c for c in pre.columns if pre[c].isin([0, 1]).all()]
        self.cont = [c for c in pre.columns if c not in self.binary]
        self.qt = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal",
            subsample=200_000, random_state=cfg.seed,
        ).fit(pre[self.cont].to_numpy(dtype=np.float32))
        self.dense_names = self.cont + self.binary
        return self

    def _select_v(self, df: pd.DataFrame, num: list[str]) -> set[str]:
        v_cols = [c for c in num if c[0] == "V" and c[1:].isdigit()]
        if not v_cols:
            return set()
        sample = df[v_cols].sample(min(self.cfg.corr_sample, len(df)), random_state=self.cfg.seed)
        groups: dict[int, list[str]] = {}
        for c in v_cols:
            groups.setdefault(int(df[c].isna().sum()), []).append(c)
        dropped: set[str] = set()
        for cols in groups.values():
            if len(cols) < 2:
                continue
            corr = sample[cols].corr().abs().to_numpy()
            kept: list[int] = []
            for i in range(len(cols)):
                if all(corr[i, j] < self.cfg.v_corr_threshold for j in kept):
                    kept.append(i)
                else:
                    dropped.add(cols[i])
        return dropped

    def _tree(self, df: pd.DataFrame) -> pd.DataFrame:
        parts = [df[self.num_cols].astype(np.float32)]
        enc = {}
        for c, freq in self.freq.items():
            values = df[c].astype(object).fillna(NA)
            enc[f"{c}_freq"] = values.map(freq).fillna(0.0).astype(np.float32)
        for c, cats in self.onehot.items():
            values = df[c].fillna(NA)
            for cat in cats:
                enc[f"{c}={cat}"] = (values == cat).astype(np.float32)
        parts.append(pd.DataFrame(enc, index=df.index))
        return pd.concat(parts, axis=1)

    def _indicator_cols(self, tree: pd.DataFrame) -> list[str]:
        rate = tree.isna().mean()
        seen: set[int] = set()
        cols = []
        for c in tree.columns:
            if rate[c] < self.cfg.indicator_min_missing:
                continue
            pattern = hash(tree[c].isna().to_numpy().tobytes())
            if pattern not in seen:
                seen.add(pattern)
                cols.append(c)
        return cols

    def _dense_pre(self, tree: pd.DataFrame) -> pd.DataFrame:
        flags = pd.DataFrame(
            {f"{c}_brak": tree[c].isna().astype(np.float32) for c in self.indicators},
            index=tree.index,
        )
        return pd.concat([tree.fillna(self.medians), flags], axis=1)

    def transform(self, df: pd.DataFrame) -> Features:
        tree = self._tree(engineer(df))
        pre = self._dense_pre(tree)
        cont = self.qt.transform(pre[self.cont].to_numpy(dtype=np.float32))
        dense = np.hstack([cont, pre[self.binary].to_numpy()]).astype(np.float32)
        return Features(tree, dense, self.dense_names)
