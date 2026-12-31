from dataclasses import dataclass

import numpy as np
import pandas as pd

ZONES = ("akceptacja", "weryfikacja", "wstrzymanie")


@dataclass(frozen=True)
class CostParams:
    review_cost: float = 5.0
    fraud_loss_mult: float = 1.0
    block_fp_rate: float = 0.10


@dataclass(frozen=True)
class Policy:
    t_review: float
    t_block: float = float("inf")


def baseline_cost(y: np.ndarray, amount: np.ndarray, p: CostParams) -> float:
    return float(p.fraud_loss_mult * amount[y == 1].sum())


def assign_zone(s: np.ndarray, policy: Policy) -> np.ndarray:
    zone = np.zeros(len(s), dtype=np.int8)
    zone[s >= policy.t_review] = 1
    zone[s >= policy.t_block] = 2
    return zone


def policy_cost(y: np.ndarray, s: np.ndarray, amount: np.ndarray,
                policy: Policy, p: CostParams) -> dict[str, float]:
    zone = assign_zone(s, policy)
    fraud = y == 1
    missed = p.fraud_loss_mult * amount[(zone == 0) & fraud].sum()
    review = p.review_cost * (zone == 1).sum()
    friction = p.block_fp_rate * amount[(zone == 2) & ~fraud].sum()
    total = float(missed + review + friction)
    base = baseline_cost(y, amount, p)
    return {
        "missed_fraud": float(missed), "review": float(review), "friction": float(friction),
        "total": total, "baseline": base, "savings": base - total,
        "savings_rate": (base - total) / base if base else 0.0,
        "n_review": int((zone == 1).sum()), "n_block": int((zone == 2).sum()),
    }


def _candidates(s: np.ndarray, n: int) -> np.ndarray:
    # Udziały alertów: gęsto (logarytmicznie) do 50%, potem co 5 p.p. aż do 100%.
    rates = np.unique(np.r_[np.geomspace(1e-4, 0.5, n), np.linspace(0.55, 1.0, 10)])
    return np.unique(np.quantile(s, 1 - rates))


def cost_curve(y: np.ndarray, s: np.ndarray, amount: np.ndarray, p: CostParams,
               n: int = 120) -> pd.DataFrame:
    rows = []
    for thr in _candidates(s, n):
        rows.append({"threshold": float(thr), "alert_rate": float((s >= thr).mean()),
                     **policy_cost(y, s, amount, Policy(thr), p)})
    return pd.DataFrame(rows).sort_values("alert_rate").reset_index(drop=True)


def optimal_threshold(y: np.ndarray, s: np.ndarray, amount: np.ndarray, p: CostParams,
                      max_alert_rate: float | None = None) -> Policy:
    curve = cost_curve(y, s, amount, p)
    if max_alert_rate is not None:
        curve = curve[curve["alert_rate"] <= max_alert_rate]
    return Policy(float(curve.loc[curve["total"].idxmin(), "threshold"]))


def optimal_policy(y: np.ndarray, s: np.ndarray, amount: np.ndarray, p: CostParams,
                   n: int = 120, n_block: int = 40) -> Policy:
    cand = _candidates(s, n)
    cand_block = _candidates(s, n_block)
    best, best_cost = Policy(float(cand[-1])), float("inf")
    for t_review in cand:
        for t_block in np.r_[cand_block[cand_block > t_review], np.inf]:
            cost = policy_cost(y, s, amount, Policy(float(t_review), float(t_block)), p)["total"]
            if cost < best_cost:
                best, best_cost = Policy(float(t_review), float(t_block)), cost
    return best
