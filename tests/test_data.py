import numpy as np

from fraudproto.data import TIME, time_split
from fraudproto.history import add_history_features, card_key


def test_split_is_chronological_and_disjoint(frame):
    split = time_split(frame, 0.7, 0.15)
    t = frame[TIME].to_numpy()
    assert t[split.train].max() < t[split.val].min() <= t[split.val].max() < t[split.test].min()
    assert len(split.train) + len(split.val) + len(split.test) == len(frame)


def test_history_matches_bruteforce(frame):
    key = card_key(frame)
    t = frame[TIME].to_numpy()
    amt = frame["TransactionAmt"].to_numpy()
    rng = np.random.default_rng(0)
    for i in rng.choice(len(frame), 200, replace=False):
        prev = (key == key[i]) & (np.arange(len(frame)) < i)
        day = prev & (t >= t[i] - 86400)
        assert frame["h_n_prev"].iloc[i] == prev.sum()
        assert frame["h_cnt_24h"].iloc[i] == day.sum()
        assert np.isclose(frame["h_amt_24h"].iloc[i], amt[day].sum(), rtol=1e-4, atol=1e-2)


def test_history_ignores_future(frame):
    cut = len(frame) // 2
    head = add_history_features(frame.iloc[:cut].drop(columns=[c for c in frame if c.startswith("h_")]))
    cols = [c for c in frame if c.startswith("h_")]
    np.testing.assert_allclose(head[cols].to_numpy(), frame.iloc[:cut][cols].to_numpy(), equal_nan=True, rtol=1e-5)
