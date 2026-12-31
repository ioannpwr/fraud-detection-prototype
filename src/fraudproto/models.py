import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import OneClassSVM

from .config import Config


def fit_logreg(x: np.ndarray, y: np.ndarray, cfg: Config) -> LogisticRegression:
    return LogisticRegression(
        C=cfg.lr_c, class_weight="balanced", max_iter=cfg.lr_max_iter,
    ).fit(x, y)


def fit_xgb(x: pd.DataFrame, y: np.ndarray, x_val: pd.DataFrame, y_val: np.ndarray,
            cfg: Config, **overrides) -> xgb.XGBClassifier:
    params = {**cfg.xgb_params, "random_state": cfg.seed, "n_jobs": -1, **overrides}
    model = xgb.XGBClassifier(**params)
    model.fit(x, y, eval_set=[(x_val, y_val)], verbose=False)
    return model


def fit_iforest(x: np.ndarray, cfg: Config) -> IsolationForest:
    return IsolationForest(
        n_estimators=cfg.if_estimators, max_samples=min(cfg.if_max_samples, len(x)),
        random_state=cfg.seed, n_jobs=-1,
    ).fit(x)


def fit_ocsvm(x: np.ndarray, cfg: Config) -> OneClassSVM:
    rng = np.random.default_rng(cfg.seed)
    idx = rng.choice(len(x), size=min(cfg.ocsvm_sample, len(x)), replace=False)
    return OneClassSVM(kernel="rbf", gamma="scale", nu=cfg.ocsvm_nu).fit(x[idx])


def anomaly_score(model, x: np.ndarray, batch_size: int = 20_000) -> np.ndarray:
    parts = [-model.score_samples(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]
    return np.concatenate(parts)
