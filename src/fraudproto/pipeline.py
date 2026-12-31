import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from . import plots
from .autoencoder import reconstruction_error, train_autoencoder
from .config import Config
from .costs import CostParams, Policy, ZONES, assign_zone, cost_curve, optimal_policy, optimal_threshold, policy_cost
from .data import AMOUNT, ID, TARGET, TIME, load_raw, time_split
from .eda import describe
from .evaluation import (ap_by_period, best_f1_threshold, bootstrap_ci, complementarity, confusion,
                         ranking_metrics, threshold_for_alert_rate, threshold_table)
from .explain import ae_reasons, format_reasons, xgb_reasons
from .features import FeatureBuilder
from .history import add_history_features
from .models import anomaly_score, fit_iforest, fit_logreg, fit_ocsvm, fit_xgb

MODELS = ["ae", "ae_legit", "iforest", "ocsvm", "logreg", "xgb"]
SEGMENT = "ProductCD"
QUEUE_COLS = [AMOUNT, "ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"]


def _save(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float))


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def train(cfg: Config) -> None:
    t0 = time.time()
    out = Path(cfg.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    df = add_history_features(load_raw(cfg.raw_dir))
    split = time_split(df, cfg.train_frac, cfg.val_frac)
    tr, va, te = split.train, split.val, split.test
    ev = np.r_[va, te]
    y = df[TARGET].to_numpy()
    _log(f"dane: {len(df)} wierszy, podział {len(tr)}/{len(va)}/{len(te)}", t0)

    eda = describe(df, split)
    _save(eda, out / "eda.json")
    plots.eda_figures(df, split, eda, out / "figures")

    fb = FeatureBuilder(cfg).fit(df.iloc[tr])
    feats = fb.transform(df)
    xd, xt = feats.dense, feats.tree
    _log(f"cechy: drzewa {xt.shape[1]}, gęste {xd.shape[1]}, odrzucone V {len(fb.v_dropped)}", t0)

    scores = pd.DataFrame({
        ID: df[ID].to_numpy()[ev], "split": np.r_[["val"] * len(va), ["test"] * len(te)],
        "y": y[ev], "amount": df[AMOUNT].to_numpy(dtype=np.float64)[ev], "time": df[TIME].to_numpy()[ev],
    })
    meta: dict = {
        "config": {k: (list(v) if isinstance(v, tuple) else str(v) if isinstance(v, Path) else v)
                   for k, v in asdict(cfg).items()},
        "n_features_tree": int(xt.shape[1]), "n_features_dense": int(xd.shape[1]),
        "n_v_dropped": len(fb.v_dropped), "n_onehot_cols": len(fb.onehot), "n_freq_cols": len(fb.freq),
        "n_indicators": len(fb.indicators),
    }

    grid, runs = [], {}
    for b in cfg.ae_bottlenecks:
        run = train_autoencoder(xd[tr], xd[va], cfg, b, cfg.seed)
        s_val = reconstruction_error(run.model, xd[va])
        grid.append({"bottleneck": b, "epochs": len(run.history),
                     "val_loss": run.history[-1]["val_loss"], **ranking_metrics(y[va], s_val)})
        runs[b] = run
        _log(f"autoenkoder b={b}: AP val {grid[-1]['ap']:.4f}", t0)
    best_b = max(grid, key=lambda r: r["ap"])["bottleneck"]
    ae = runs[best_b]
    scores["ae"] = reconstruction_error(ae.model, xd[ev])
    meta["ae_grid"], meta["ae_bottleneck"], meta["ae_history"] = grid, best_b, ae.history

    seeds = []
    for seed in cfg.ae_seeds:
        run = ae if seed == cfg.seed else train_autoencoder(xd[tr], xd[va], cfg, best_b, seed)
        seeds.append({"seed": seed, **ranking_metrics(y[te], reconstruction_error(run.model, xd[te]))})
    meta["ae_seeds"] = seeds
    _log("autoenkoder: powtórzenia zakończone", t0)

    legit_tr, legit_va = tr[y[tr] == 0], va[y[va] == 0]
    ae_legit = train_autoencoder(xd[legit_tr], xd[legit_va], cfg, best_b, cfg.seed)
    scores["ae_legit"] = reconstruction_error(ae_legit.model, xd[ev])

    scores["iforest"] = anomaly_score(fit_iforest(xd[tr], cfg), xd[ev])
    _log("isolation forest", t0)
    scores["ocsvm"] = anomaly_score(fit_ocsvm(xd[tr], cfg), xd[ev])
    _log("one-class svm", t0)
    scores["logreg"] = fit_logreg(xd[tr], y[tr], cfg).predict_proba(xd[ev])[:, 1]
    _log("regresja logistyczna", t0)
    booster = fit_xgb(xt.iloc[tr], y[tr], xt.iloc[va], y[va], cfg)
    scores["xgb"] = booster.predict_proba(xt.iloc[ev])[:, 1]
    meta["xgb_best_iteration"] = int(booster.best_iteration)
    _log(f"xgboost: {booster.best_iteration} drzew", t0)

    gain = booster.get_booster().get_score(importance_type="gain")
    total = sum(gain.values())
    meta["xgb_importance"] = [{"feature": k, "gain_share": v / total}
                              for k, v in sorted(gain.items(), key=lambda kv: -kv[1])[:25]]

    scenarios = []
    t_train = df[TIME].to_numpy()[tr]
    for frac in cfg.label_fractions:
        sub = tr[: int(len(tr) * frac)]
        if y[sub].sum() < 10:
            continue
        m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                              colsample_bytree=0.5, tree_method="hist", n_jobs=-1,
                              random_state=cfg.seed).fit(xt.iloc[sub], y[sub])
        scenarios.append({
            "fraction": frac, "n": int(len(sub)), "n_fraud": int(y[sub].sum()),
            "days": float((t_train[len(sub) - 1] - t_train[0]) / 86400),
            **ranking_metrics(y[te], m.predict_proba(xt.iloc[te])[:, 1]),
        })
    meta["label_scenarios"] = scenarios
    _log("scenariusze dostępności etykiet", t0)

    test_scores = scores[scores["split"] == "test"]
    top = test_scores.nlargest(200, "xgb").index.to_numpy()
    rows = ev[top]
    queue = df.iloc[rows][[ID] + [c for c in QUEUE_COLS if c in df]].reset_index(drop=True)
    queue["isFraud"] = y[rows]
    queue["score_xgb"] = scores.loc[top, "xgb"].to_numpy()
    queue["score_ae"] = scores.loc[top, "ae"].to_numpy()
    queue["powody_xgb"] = [format_reasons(r) for r in xgb_reasons(booster, xt.iloc[rows])]
    queue["powody_ae"] = [format_reasons(r) for r in ae_reasons(ae.model, xd[rows], feats.dense_names)]
    queue.to_csv(out / "alert_queue.csv", index=False)

    meta["runtime_s"] = time.time() - t0
    scores.to_parquet(out / "scores.parquet", index=False)
    _save(meta, out / "train_meta.json")
    _log("zapisano wyniki uczenia", t0)


def evaluate(cfg: Config) -> dict:
    out = Path(cfg.out_dir)
    scores = pd.read_parquet(out / "scores.parquet")
    scores = scores.merge(load_raw(cfg.raw_dir)[[ID, SEGMENT]], on=ID, how="left")
    meta = json.loads((out / "train_meta.json").read_text())
    val, test = scores[scores["split"] == "val"], scores[scores["split"] == "test"]
    yv, yt = val["y"].to_numpy(), test["y"].to_numpy()
    av, at = val["amount"].to_numpy(), test["amount"].to_numpy()
    models = [m for m in MODELS if m in scores]
    p = CostParams(cfg.review_cost, cfg.fraud_loss_mult, cfg.block_fp_rate)
    res: dict = {"models": {}, "cost_params": asdict(p)}

    for m in models:
        sv, st = val[m].to_numpy(), test[m].to_numpy()
        thr_f1 = best_f1_threshold(yv, sv)
        at_rates = []
        for rate in cfg.alert_rates:
            thr = threshold_for_alert_rate(sv, rate)
            cost = policy_cost(yt, st, at, Policy(thr), p)
            at_rates.append({"target_rate": rate, "threshold": thr, **confusion(yt, st >= thr, at),
                             "savings": cost["savings"], "savings_rate": cost["savings_rate"]})
        pol = optimal_threshold(yv, sv, av, p)
        zones = optimal_policy(yv, sv, av, p)
        res["models"][m] = {
            "val": ranking_metrics(yv, sv),
            "test": ranking_metrics(yt, st),
            "test_ci": bootstrap_ci(yt, st, cfg.bootstrap_rounds, cfg.seed),
            "f1_threshold": {"threshold": thr_f1, **confusion(yt, st >= thr_f1, at),
                             "savings_rate": policy_cost(yt, st, at, Policy(thr_f1), p)["savings_rate"]},
            "at_alert_rates": at_rates,
            "cost_single": {"threshold": pol.t_review, "val_alert_rate": float((sv >= pol.t_review).mean()),
                            **confusion(yt, st >= pol.t_review, at), **policy_cost(yt, st, at, pol, p)},
            "cost_zones": {"t_review": zones.t_review, "t_block": zones.t_block,
                           "zone_share": {z: float((assign_zone(st, zones) == i).mean())
                                          for i, z in enumerate(ZONES)},
                           **policy_cost(yt, st, at, zones, p)},
        }

    sens = []
    for m in ("ae", "xgb"):
        sv, st = val[m].to_numpy(), test[m].to_numpy()
        for rc in cfg.review_costs_grid:
            for mult in cfg.loss_mult_grid:
                q = CostParams(rc, mult, cfg.block_fp_rate)
                pol = optimal_threshold(yv, sv, av, q)
                c = policy_cost(yt, st, at, pol, q)
                sens.append({"model": m, "review_cost": rc, "loss_mult": mult,
                             "alert_rate": float((st >= pol.t_review).mean()),
                             "savings_rate": c["savings_rate"], "savings": c["savings"]})
        for rate in cfg.block_fp_grid:
            q = CostParams(cfg.review_cost, cfg.fraud_loss_mult, rate)
            zones = optimal_policy(yv, sv, av, q)
            c = policy_cost(yt, st, at, zones, q)
            sens.append({"model": m, "block_fp_rate": rate, "n_review": c["n_review"],
                         "n_block": c["n_block"], "savings_rate": c["savings_rate"]})
    res["sensitivity"] = sens

    res["complementarity"] = [complementarity(yt, test["xgb"].to_numpy(), test["ae"].to_numpy(), r)
                              for r in cfg.alert_rates]
    res["weekly"] = {m: ap_by_period(yt, test[m].to_numpy(), test["time"].to_numpy(), 7 * 86400)
                     .to_dict("records") for m in models}
    rates = np.geomspace(0.001, 0.3, 40)
    res["tradeoff"] = {m: threshold_table(yt, test[m].to_numpy(), at, rates).to_dict("records")
                       for m in models}
    res["cost_curves"] = {m: cost_curve(yt, test[m].to_numpy(), at, p)[["alert_rate", "total", "savings_rate"]]
                          .to_dict("records") for m in models}
    top = test.nlargest(int(len(test) * cfg.top_profile_rate), "ae")
    res["ae_top"] = {"rate": cfg.top_profile_rate, "n": int(len(top)), "n_fraud": int(top["y"].sum())}
    res["segments"] = [
        {"segment": seg, "n": int(len(g)), "share": len(g) / len(test), "fraud_rate": float(g["y"].mean()),
         "share_top_ae": float((top[SEGMENT] == seg).mean()),
         "ae": ranking_metrics(g["y"].to_numpy(), g["ae"].to_numpy()),
         "xgb": ranking_metrics(g["y"].to_numpy(), g["xgb"].to_numpy())}
        for seg, g in test.groupby(SEGMENT) if g["y"].nunique() == 2
    ]
    seeds = pd.DataFrame(meta["ae_seeds"])
    res["ae_seed_stats"] = {k: {"mean": float(seeds[k].mean()), "std": float(seeds[k].std())}
                            for k in ("roc_auc", "ap")}
    res["test_summary"] = {"n": int(len(test)), "n_fraud": int(yt.sum()), "fraud_rate": float(yt.mean()),
                           "fraud_amount": float(at[yt == 1].sum()), "amount": float(at.sum())}
    _save(res, out / "results.json")
    plots.result_figures(scores, res, meta, out / "figures")
    return res


def run(cfg: Config) -> dict:
    train(cfg)
    return evaluate(cfg)
