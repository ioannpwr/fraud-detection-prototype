from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import AMOUNT, TARGET, TIME, Split

LABELS = {
    "ae": "Autoenkoder (bez etykiet)", "ae_legit": "Autoenkoder (transakcje legalne)",
    "iforest": "Isolation Forest", "ocsvm": "One-Class SVM",
    "logreg": "Regresja logistyczna", "xgb": "XGBoost",
}
STYLES = {
    "ae": ("#000000", "-", 2.0), "ae_legit": ("#000000", "--", 1.4),
    "iforest": ("#7a7a7a", "-.", 1.4), "ocsvm": ("#7a7a7a", ":", 1.6),
    "logreg": ("#1f5fa8", "--", 1.4), "xgb": ("#1f5fa8", "-", 2.0),
}
SIZE = (6.1, 3.7)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#dddddd", "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 220,
})


def _decimal_commas(fig) -> None:
    fig.canvas.draw()
    for ax in fig.axes:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t.get_text().replace(".", ",") for t in axis.get_ticklabels()]
            if not any(labels) or not any(t.get_visible() for t in axis.get_ticklabels()):
                continue
            axis.set_ticks(axis.get_ticklocs())
            axis.set_ticklabels(labels)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    _decimal_commas(fig)
    fig.savefig(path)
    plt.close(fig)


def _line(ax, x, y, model: str, **kw) -> None:
    color, ls, lw = STYLES[model]
    ax.plot(x, y, color=color, linestyle=ls, linewidth=lw, label=LABELS[model], **kw)


def _pct(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=None)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def eda_figures(df: pd.DataFrame, split: Split, eda: dict, figdir: Path) -> None:
    weekly = pd.DataFrame(eda["weekly"])
    fig, ax = plt.subplots(figsize=SIZE)
    ax.bar(weekly["week"], weekly["n"] / 1000, color="#c9c9c9", label="Liczba transakcji (tys.)")
    ax.set_xlabel("Tydzień od początku zbioru")
    ax.set_ylabel("Liczba transakcji (tys.)")
    ax2 = ax.twinx()
    ax2.plot(weekly["week"], weekly["fraud_rate"], color="#000000", marker="o", markersize=3,
             label="Udział nadużyć")
    ax2.set_ylabel("Udział nadużyć")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    _pct(ax2)
    t0 = df[TIME].min()
    for name in ("val", "test"):
        start = (df[TIME].to_numpy()[split.named()[name][0]] - t0) / (7 * 86400)
        ax.axvline(start - 0.5, color="#1f5fa8", linestyle="--", linewidth=1)
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper center", ncol=2, fontsize=9)
    _save(fig, figdir / "eda_weekly.png")

    y = df[TARGET].to_numpy()
    amt = np.log10(df[AMOUNT].to_numpy(dtype=np.float64).clip(min=0.1))
    fig, ax = plt.subplots(figsize=SIZE)
    bins = np.linspace(amt.min(), amt.max(), 60)
    ax.hist(amt[y == 0], bins=bins, density=True, color="#c9c9c9", label="Transakcje legalne")
    ax.hist(amt[y == 1], bins=bins, density=True, histtype="step", color="#000000", linewidth=1.5,
            label="Nadużycia")
    ax.set_xlabel(r"Kwota transakcji (skala logarytmiczna, log$_{\mathregular{10}}$)")
    ax.set_ylabel("Gęstość")
    ax.legend()
    _save(fig, figdir / "eda_amount.png")

    missing = np.array(list(eda["missing_per_column"].values()))
    fig, ax = plt.subplots(figsize=SIZE)
    ax.hist(missing, bins=np.linspace(0, 1, 21), color="#7a7a7a", edgecolor="white")
    ax.set_xlabel("Udział braków danych w kolumnie")
    ax.set_ylabel("Liczba kolumn")
    _pct(ax, "x")
    _save(fig, figdir / "eda_missing.png")

    hours = pd.DataFrame(eda["by_hour"])
    fig, ax = plt.subplots(figsize=SIZE)
    ax.bar(hours["hour"], hours["n"] / 1000, color="#c9c9c9")
    ax.set_xlabel("Godzina doby (względem początku osi czasu zbioru)")
    ax.set_ylabel("Liczba transakcji (tys.)")
    ax2 = ax.twinx()
    ax2.plot(hours["hour"], hours["fraud_rate"], color="#000000", marker="o", markersize=3)
    ax2.set_ylabel("Udział nadużyć")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    _pct(ax2)
    _save(fig, figdir / "eda_hour.png")

    if "by_ProductCD" in eda:
        prod = pd.DataFrame(eda["by_ProductCD"])
        fig, ax = plt.subplots(figsize=SIZE)
        ax.bar(prod["value"], prod["fraud_rate"], color="#7a7a7a")
        for i, r in prod.iterrows():
            ax.text(i, r["fraud_rate"], f"{r['share']:.0%} transakcji", ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("Kategoria produktu (ProductCD)")
        ax.set_ylabel("Udział nadużyć")
        _pct(ax)
        _save(fig, figdir / "eda_product.png")


def result_figures(scores: pd.DataFrame, res: dict, meta: dict, figdir: Path) -> None:
    test = scores[scores["split"] == "test"]
    y = test["y"].to_numpy()
    models = list(res["models"])

    fig, ax = plt.subplots(figsize=SIZE)
    for m in models:
        fpr, tpr, _ = roc_curve(y, test[m])
        _line(ax, fpr, tpr, m)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=0.8)
    ax.set_xlabel("Odsetek fałszywie dodatnich (FPR)")
    ax.set_ylabel("Czułość (TPR)")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, figdir / "roc.png")

    fig, ax = plt.subplots(figsize=SIZE)
    for m in models:
        precision, recall, _ = precision_recall_curve(y, test[m])
        _line(ax, recall, precision, m)
    ax.axhline(y.mean(), color="#bbbbbb", linewidth=0.8)
    ax.set_xlabel("Czułość")
    ax.set_ylabel("Precyzja")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, figdir / "pr.png")

    err = np.log10(test["ae"].to_numpy())
    fig, ax = plt.subplots(figsize=SIZE)
    bins = np.linspace(np.percentile(err, 0.1), np.percentile(err, 99.95), 70)
    ax.hist(err[y == 0], bins=bins, density=True, color="#c9c9c9", label="Transakcje legalne")
    ax.hist(err[y == 1], bins=bins, density=True, histtype="step", color="#000000", linewidth=1.5,
            label="Nadużycia")
    ax.set_xlabel(r"Błąd rekonstrukcji (log$_{\mathregular{10}}$)")
    ax.set_ylabel("Gęstość")
    ax.legend()
    _save(fig, figdir / "ae_error.png")

    hist = pd.DataFrame(meta["ae_history"])
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(hist["epoch"], hist["train_loss"], color="#7a7a7a", linestyle="--", label="Zbiór uczący (z szumem)")
    ax.plot(hist["epoch"], hist["val_loss"], color="#000000", label="Zbiór walidacyjny")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Średni błąd kwadratowy rekonstrukcji")
    ax.legend()
    _save(fig, figdir / "ae_training.png")

    fig, axes = plt.subplots(1, 2, figsize=(SIZE[0], 3.2), sharey=True)
    for ax, key, label in zip(axes, ("recall", "precision"), ("Czułość", "Precyzja")):
        for m in ("ae", "iforest", "logreg", "xgb"):
            if m in res["tradeoff"]:
                table = pd.DataFrame(res["tradeoff"][m])
                _line(ax, table["alert_rate"], table[key], m)
        ax.set_xscale("log")
        ax.set_xlabel("Udział transakcji oznaczonych alertem")
        ax.set_title(label, fontsize=10)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    axes[0].legend(fontsize=8)
    _save(fig, figdir / "tradeoff.png")

    fig, ax = plt.subplots(figsize=SIZE)
    for m in ("ae", "iforest", "logreg", "xgb"):
        if m in res["cost_curves"]:
            curve = pd.DataFrame(res["cost_curves"][m])
            _line(ax, curve["alert_rate"], curve["savings_rate"], m)
    ax.axhline(0, color="#bbbbbb", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_ylim(bottom=-0.5)
    ax.set_xlabel("Udział transakcji kierowanych do weryfikacji")
    ax.set_ylabel("Ograniczenie kosztu względem braku systemu")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
    _pct(ax)
    ax.legend(fontsize=8)
    _save(fig, figdir / "cost_curve.png")

    sens = pd.DataFrame([r for r in res["sensitivity"] if "review_cost" in r])
    fig, axes = plt.subplots(1, 2, figsize=(SIZE[0], 3.0), sharey=True)
    for ax, m in zip(axes, ("ae", "xgb")):
        grid = sens[sens["model"] == m].pivot(index="loss_mult", columns="review_cost", values="savings_rate")
        im = ax.imshow(grid.to_numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto", origin="lower")
        ax.set_xticks(range(grid.shape[1]), [f"{c:g}" for c in grid.columns])
        ax.set_yticks(range(grid.shape[0]), [f"{c:g}" for c in grid.index])
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid.to_numpy()[i, j]
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else "black")
        ax.set_title(LABELS[m], fontsize=10)
        ax.set_xlabel("Koszt weryfikacji jednego alertu")
        ax.grid(False)
    axes[0].set_ylabel("Mnożnik straty z nadużycia")
    _save(fig, figdir / "sensitivity.png")

    sc = pd.DataFrame(meta["label_scenarios"])
    if len(sc):
        fig, ax = plt.subplots(figsize=SIZE)
        ax.plot(sc["fraction"], sc["ap"], color="#1f5fa8", marker="o", label="XGBoost (część etykiet)")
        ax.axhline(res["models"]["ae"]["test"]["ap"], color="#000000", label=LABELS["ae"])
        ax.axhline(res["models"]["iforest"]["test"]["ap"], color="#7a7a7a", linestyle="-.", label=LABELS["iforest"])
        ax.set_xscale("log")
        ax.set_xlabel("Część okresu uczącego z dostępnymi etykietami")
        ax.set_ylabel("Średnia precyzja AP (zbiór testowy)")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.legend(fontsize=8)
        _save(fig, figdir / "label_scenarios.png")

    fig, ax = plt.subplots(figsize=SIZE)
    for m in ("ae", "iforest", "logreg", "xgb"):
        weekly = pd.DataFrame(res["weekly"].get(m, []))
        if len(weekly):
            _line(ax, weekly["period"] + 1, weekly["ap"], m, marker="o", markersize=3)
    ax.set_xticks(range(1, len(res["weekly"]["xgb"]) + 1))
    ax.set_xlabel("Tydzień okresu testowego")
    ax.set_ylabel("Średnia precyzja (AP)")
    ax.legend(fontsize=8)
    _save(fig, figdir / "weekly_ap.png")

    imp = pd.DataFrame(meta["xgb_importance"]).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(SIZE[0], 4.0))
    ax.barh(imp["feature"], imp["gain_share"], color="#7a7a7a")
    ax.set_xlabel("Udział w łącznym zysku informacyjnym (gain)")
    _pct(ax, "x")
    _save(fig, figdir / "xgb_importance.png")
