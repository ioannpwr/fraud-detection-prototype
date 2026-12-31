import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def ranking_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s))}


def bootstrap_ci(y: np.ndarray, s: np.ndarray, rounds: int, seed: int) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y)
    auc, ap = [], []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        auc.append(roc_auc_score(y[idx], s[idx]))
        ap.append(average_precision_score(y[idx], s[idx]))
    q = [2.5, 97.5]
    return {"roc_auc": np.percentile(auc, q).tolist(), "ap": np.percentile(ap, q).tolist()}


def confusion(y: np.ndarray, alert: np.ndarray, amount: np.ndarray) -> dict[str, float]:
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    tn = int((~alert & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fraud_amount = amount[y == 1].sum()
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "alert_rate": float(alert.mean()),
        "precision": precision, "recall": recall, "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "value_recall": float(amount[alert & (y == 1)].sum() / fraud_amount) if fraud_amount else 0.0,
    }


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    precision, recall, thr = precision_recall_curve(y, s)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def threshold_for_alert_rate(s: np.ndarray, rate: float) -> float:
    return float(np.quantile(s, 1 - rate))


def threshold_table(y: np.ndarray, s: np.ndarray, amount: np.ndarray,
                    rates: np.ndarray) -> pd.DataFrame:
    rows = []
    for rate in rates:
        thr = threshold_for_alert_rate(s, rate)
        rows.append({"threshold": thr, **confusion(y, s >= thr, amount)})
    return pd.DataFrame(rows)


def ap_by_period(y: np.ndarray, s: np.ndarray, t: np.ndarray, seconds: int) -> pd.DataFrame:
    period = ((t - t.min()) // seconds).astype(int)
    rows = []
    for p in np.unique(period):
        m = period == p
        if y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        rows.append({"period": int(p), "n": int(m.sum()), "fraud_rate": float(y[m].mean()),
                     **ranking_metrics(y[m], s[m])})
    return pd.DataFrame(rows)


def complementarity(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, rate: float) -> dict[str, float]:
    a = s_a >= threshold_for_alert_rate(s_a, rate)
    b = s_b >= threshold_for_alert_rate(s_b, rate)
    fraud = y == 1
    n = fraud.sum()
    return {
        "alert_rate": rate,
        "recall_a": float((a & fraud).sum() / n),
        "recall_b": float((b & fraud).sum() / n),
        "recall_union": float(((a | b) & fraud).sum() / n),
        "only_a": float((a & ~b & fraud).sum() / n),
        "only_b": float((b & ~a & fraud).sum() / n),
        "union_alert_rate": float((a | b).mean()),
    }
