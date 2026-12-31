import numpy as np
import pandas as pd

from .data import AMOUNT, ID, TARGET, TIME, Split

DAY = 86400


def _rate_by(df: pd.DataFrame, col: str, top: int = 10) -> list[dict]:
    values = df[col].astype(object).fillna("brak danych")
    g = df.groupby(values)[TARGET].agg(["size", "mean"]).sort_values("size", ascending=False).head(top)
    return [{"value": str(k), "n": int(r["size"]), "share": float(r["size"] / len(df)),
             "fraud_rate": float(r["mean"])} for k, r in g.iterrows()]


def describe(df: pd.DataFrame, split: Split) -> dict:
    y = df[TARGET].to_numpy()
    amt = df[AMOUNT].to_numpy(dtype=np.float64)
    t = df[TIME].to_numpy()
    extra = [c for c in df.columns if c.startswith("h_") or c == "has_identity"]
    missing = df.drop(columns=[ID, TARGET, *extra]).isna().mean()
    groups = {
        "C": [c for c in df if c[0] == "C" and c[1:].isdigit()],
        "D": [c for c in df if c[0] == "D" and c[1:].isdigit()],
        "M": [c for c in df if c[0] == "M" and c[1:].isdigit()],
        "V": [c for c in df if c[0] == "V" and c[1:].isdigit()],
        "id": [c for c in df if c.startswith("id_")],
    }
    hour = (t // 3600) % 24
    out = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1] - len(extra)),
        "n_fraud": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "days": float((t.max() - t.min()) / DAY),
        "has_identity_share": float(df["has_identity"].mean()) if "has_identity" in df else None,
        "amount": {
            name: {"mean": float(a.mean()), "median": float(np.median(a)),
                   "p95": float(np.percentile(a, 95)), "max": float(a.max()), "sum": float(a.sum())}
            for name, a in (("legit", amt[y == 0]), ("fraud", amt[y == 1]))
        },
        "fraud_amount_share": float(amt[y == 1].sum() / amt.sum()),
        "missing": {
            "columns_any": int((missing > 0).sum()),
            "columns_over_50": int((missing > 0.5).sum()),
            "columns_over_90": int((missing > 0.9).sum()),
            "by_group": {g: float(missing[cols].mean()) for g, cols in groups.items() if cols},
        },
        "group_sizes": {g: len(cols) for g, cols in groups.items()},
        "by_hour": [{"hour": int(h), "n": int((hour == h).sum()), "fraud_rate": float(y[hour == h].mean())}
                    for h in range(24)],
        "splits": {},
    }
    for col in ("ProductCD", "card4", "card6", "DeviceType", "P_emaildomain"):
        if col in df:
            out[f"by_{col}"] = _rate_by(df, col)
    for name, idx in split.named().items():
        out["splits"][name] = {
            "n": int(len(idx)), "n_fraud": int(y[idx].sum()), "fraud_rate": float(y[idx].mean()),
            "day_from": float((t[idx].min() - t.min()) / DAY), "day_to": float((t[idx].max() - t.min()) / DAY),
            "fraud_amount": float(amt[idx][y[idx] == 1].sum()), "amount": float(amt[idx].sum()),
        }
    week = ((t - t.min()) // (7 * DAY)).astype(int)
    out["weekly"] = [{"week": int(w), "n": int((week == w).sum()), "fraud_rate": float(y[week == w].mean())}
                     for w in np.unique(week)]
    out["missing_per_column"] = missing.round(4).to_dict()
    return out
