from pathlib import Path

import numpy as np
import pandas as pd

DOMAINS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "outlook.com",
           "icloud.com", "protonmail.com", "mail.com", "live.com", "msn.com", "comcast.net",
           "att.net", "verizon.net"]


def make_dataset(n: int = 6000, n_v: int = 24, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(86400, 86400 * 182, n))
    hour = (t // 3600) % 24
    product = rng.choice(list("WCHRS"), n, p=[0.74, 0.12, 0.06, 0.06, 0.02])
    amount = np.round(np.exp(rng.normal(4.2, 1.0, n)), 2)
    card1 = rng.integers(1000, 1300, n)
    p_email = rng.choice(DOMAINS, n)
    c1 = rng.poisson(2, n).astype(float)
    logit = (-4.3 + 1.6 * (product == "C") + 0.9 * np.isin(p_email, ["protonmail.com", "mail.com"])
             + 0.25 * c1 + 0.5 * (hour < 6) + 0.3 * np.log(amount / 60))
    v_signal = rng.normal(0, 1, n)
    logit += 0.8 * v_signal
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    trans = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n),
        "isFraud": y, "TransactionDT": t, "TransactionAmt": amount, "ProductCD": product,
        "card1": card1, "card2": rng.choice([111.0, 321.0, 555.0, np.nan], n),
        "card3": rng.choice([150.0, 185.0], n, p=[0.9, 0.1]),
        "card4": rng.choice(["visa", "mastercard", "american express", "discover"], n),
        "card5": rng.choice([226.0, 224.0, 166.0, np.nan], n),
        "card6": rng.choice(["debit", "credit"], n, p=[0.75, 0.25]),
        "addr1": rng.choice([299.0, 325.0, 204.0, 264.0, np.nan], n), "addr2": 87.0,
        "dist1": np.where(rng.random(n) < 0.6, np.nan, rng.exponential(100, n)),
        "dist2": np.where(rng.random(n) < 0.93, np.nan, rng.exponential(200, n)),
        "P_emaildomain": np.where(rng.random(n) < 0.15, None, p_email),
        "R_emaildomain": np.where(rng.random(n) < 0.75, None, rng.choice(DOMAINS, n)),
    })
    trans["C1"] = c1
    for i in range(2, 15):
        trans[f"C{i}"] = rng.poisson(1.5, n).astype(float)
    for i in range(1, 16):
        trans[f"D{i}"] = np.where(rng.random(n) < 0.3 + 0.03 * i, np.nan, rng.integers(0, 600, n))
    for i in range(1, 10):
        trans[f"M{i}"] = rng.choice(["T", "F", None], n, p=[0.4, 0.2, 0.4])
    block = rng.random(n) < 0.4
    for i in range(1, n_v + 1):
        base = v_signal if i <= 3 else rng.normal(0, 1, n)
        col = base + rng.normal(0, 0.05 if i % 4 == 0 else 1.0, n) if i > 3 else base + rng.normal(0, 0.5, n)
        trans[f"V{i}"] = np.where(block & (i > n_v // 2), np.nan, col)

    idx = rng.random(n) < 0.25
    m = int(idx.sum())
    ident = pd.DataFrame({"TransactionID": trans.loc[idx, "TransactionID"].to_numpy()})
    for i in range(1, 12):
        ident[f"id_{i:02d}"] = np.where(rng.random(m) < 0.3, np.nan, rng.normal(0, 10, m))
    for i in (12, 15, 16, 28, 29, 35, 36, 37, 38):
        ident[f"id_{i}"] = rng.choice(["Found", "NotFound", None], m)
    ident["id_30"] = rng.choice([f"Windows {v}" for v in (7, 8, 10)] + [f"iOS 11.{v}" for v in range(8)]
                                + [f"Android {v}" for v in range(5, 10)] + [None], m)
    ident["id_31"] = rng.choice([f"chrome {v}.0" for v in range(60, 72)] + ["safari generic", None], m)
    ident["id_33"] = rng.choice(["1920x1080", "1366x768", "2208x1242", None], m)
    ident["DeviceType"] = rng.choice(["desktop", "mobile", None], m, p=[0.55, 0.4, 0.05])
    ident["DeviceInfo"] = rng.choice([f"SM-G{v}" for v in range(900, 930)] + ["Windows", "iOS Device", "MacOS", None], m)
    return trans, ident


def write_dataset(raw_dir: Path, **kwargs) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    trans, ident = make_dataset(**kwargs)
    trans.to_csv(raw_dir / "train_transaction.csv", index=False)
    ident.to_csv(raw_dir / "train_identity.csv", index=False)
