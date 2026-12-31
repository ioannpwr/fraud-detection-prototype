import json

import pandas as pd

from fraudproto import pipeline


def test_end_to_end_on_synthetic_data(cfg):
    res = pipeline.run(cfg)
    out = cfg.out_dir
    scores = pd.read_parquet(out / "scores.parquet")
    assert set(pipeline.MODELS) <= set(scores.columns)
    assert scores[pipeline.MODELS].notna().all().all()
    assert res["models"]["xgb"]["test"]["roc_auc"] > 0.6
    for m in pipeline.MODELS:
        assert 0.0 <= res["models"][m]["test"]["ap"] <= 1.0
    assert json.loads((out / "eda.json").read_text())["n_rows"] == 5000
    assert len(pd.read_csv(out / "alert_queue.csv")) > 0
    assert len(list((out / "figures").glob("*.png"))) >= 12
