import numpy as np
import pandas as pd
import xgboost as xgb

from .autoencoder import Autoencoder, reconstruction_error


def xgb_reasons(model: xgb.XGBClassifier, x: pd.DataFrame, k: int = 5) -> list[list[tuple[str, float]]]:
    contrib = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
    top = np.argsort(-contrib, axis=1)[:, :k]
    names = np.asarray(x.columns)
    return [[(names[j], float(contrib[i, j])) for j in row] for i, row in enumerate(top)]


def ae_reasons(model: Autoencoder, x: np.ndarray, names: list[str], k: int = 5) -> list[list[tuple[str, float]]]:
    err = reconstruction_error(model, x, per_feature=True)
    share = err / err.sum(axis=1, keepdims=True)
    top = np.argsort(-share, axis=1)[:, :k]
    return [[(names[j], float(share[i, j])) for j in row] for i, row in enumerate(top)]


def format_reasons(reasons: list[tuple[str, float]]) -> str:
    return "; ".join(f"{name} ({value:+.2f})" for name, value in reasons)
