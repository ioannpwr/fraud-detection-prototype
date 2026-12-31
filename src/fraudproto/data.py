from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ID = "TransactionID"
TARGET = "isFraud"
TIME = "TransactionDT"
AMOUNT = "TransactionAmt"


def load_raw(raw_dir: Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    cache = raw_dir / "train_merged.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    trans = pd.read_csv(raw_dir / "train_transaction.csv")
    ident = pd.read_csv(raw_dir / "train_identity.csv")
    trans["has_identity"] = trans[ID].isin(ident[ID]).astype("int8")
    df = trans.merge(ident, on=ID, how="left")
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    df = df.sort_values([TIME, ID], kind="stable").reset_index(drop=True)
    df.to_parquet(cache, index=False)
    return df


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def named(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "val": self.val, "test": self.test}


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> Split:
    t = df[TIME].to_numpy()
    if np.any(np.diff(t) < 0):
        raise ValueError("ramka danych musi być posortowana według czasu")
    t_train = np.quantile(t, train_frac)
    t_val = np.quantile(t, train_frac + val_frac)
    idx = np.arange(len(df))
    return Split(idx[t < t_train], idx[(t >= t_train) & (t < t_val)], idx[t >= t_val])
