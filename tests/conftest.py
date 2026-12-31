import pandas as pd
import pytest

from fraudproto.config import Config
from fraudproto.data import load_raw
from fraudproto.history import add_history_features
from fraudproto.synthetic import write_dataset


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw")
    write_dataset(path, n=5000, n_v=16, seed=1)
    return path


@pytest.fixture(scope="session")
def frame(raw_dir) -> pd.DataFrame:
    return add_history_features(load_raw(raw_dir))


@pytest.fixture()
def cfg(raw_dir, tmp_path) -> Config:
    return Config(
        raw_dir=raw_dir, out_dir=tmp_path / "out", ae_max_epochs=3, ae_bottlenecks=(4,),
        ae_seeds=(42, 43), if_estimators=20, if_max_samples=256, ocsvm_sample=500,
        bootstrap_rounds=10, label_fractions=(0.5, 1.0), corr_sample=2000,
        xgb_params=dict(n_estimators=40, learning_rate=0.2, max_depth=4, tree_method="hist",
                        eval_metric="aucpr", early_stopping_rounds=10),
    )
