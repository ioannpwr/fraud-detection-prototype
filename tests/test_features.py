import numpy as np

from fraudproto.data import TARGET, time_split
from fraudproto.features import FeatureBuilder


def test_features_do_not_depend_on_labels_or_other_rows(frame, cfg):
    split = time_split(frame, 0.7, 0.15)
    fb = FeatureBuilder(cfg).fit(frame.iloc[split.train])
    test = frame.iloc[split.test]
    full = fb.transform(test)
    flipped = test.copy()
    flipped[TARGET] = 1 - flipped[TARGET]
    assert np.array_equal(fb.transform(flipped).dense, full.dense)
    part = fb.transform(test.iloc[:50])
    np.testing.assert_allclose(part.dense, full.dense[:50], rtol=1e-6)


def test_dense_matrix_is_finite_and_named(frame, cfg):
    split = time_split(frame, 0.7, 0.15)
    fb = FeatureBuilder(cfg).fit(frame.iloc[split.train])
    feats = fb.transform(frame.iloc[split.val])
    assert np.isfinite(feats.dense).all()
    assert feats.dense.shape[1] == len(feats.dense_names) == len(set(feats.dense_names))
    assert TARGET not in feats.tree.columns


def test_unseen_category_gets_zero_frequency(frame, cfg):
    split = time_split(frame, 0.7, 0.15)
    fb = FeatureBuilder(cfg).fit(frame.iloc[split.train])
    row = frame.iloc[split.test[:1]].copy()
    row["card1"] = 999_999
    assert fb.transform(row).tree["card1_freq"].iloc[0] == 0.0
