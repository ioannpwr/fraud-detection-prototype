import numpy as np

from fraudproto.costs import CostParams, Policy, assign_zone, baseline_cost, optimal_policy, optimal_threshold, policy_cost
from fraudproto.evaluation import confusion

Y = np.array([0, 0, 1, 0, 1, 0])
S = np.array([0.1, 0.2, 0.3, 0.6, 0.8, 0.9])
AMT = np.array([10.0, 20.0, 100.0, 40.0, 300.0, 50.0])
P = CostParams(review_cost=5.0, fraud_loss_mult=1.0, block_fp_rate=0.1)


def test_baseline_is_sum_of_fraud_amounts():
    assert baseline_cost(Y, AMT, P) == 400.0


def test_single_threshold_cost():
    cost = policy_cost(Y, S, AMT, Policy(0.5), P)
    assert cost["missed_fraud"] == 100.0
    assert cost["review"] == 15.0
    assert cost["total"] == 115.0
    assert cost["savings"] == 285.0


def test_three_zone_cost():
    cost = policy_cost(Y, S, AMT, Policy(0.25, 0.7), P)
    assert assign_zone(S, Policy(0.25, 0.7)).tolist() == [0, 0, 1, 1, 2, 2]
    assert cost["missed_fraud"] == 0.0
    assert cost["review"] == 10.0
    assert cost["friction"] == 5.0


def test_optimal_threshold_beats_extremes():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    s = rng.normal(y * 2.0, 1.0)
    amt = rng.exponential(100, 4000)
    best = policy_cost(y, s, amt, optimal_threshold(y, s, amt, P), P)["total"]
    assert best <= policy_cost(y, s, amt, Policy(s.max() + 1), P)["total"]
    assert best <= policy_cost(y, s, amt, Policy(s.min()), P)["total"]
    zones = policy_cost(y, s, amt, optimal_policy(y, s, amt, P), P)["total"]
    assert zones <= best + 1e-9


def test_confusion_counts():
    c = confusion(Y, S >= 0.5, AMT)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 2, 1, 2)
    assert np.isclose(c["value_recall"], 0.75)
