"""Graficos de evaluacion (PNG) para MLflow."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from attrition.metrics import (  # noqa: E402
    auc,
    calibration_table,
    confusion,
    expected_calibration_error,
    gains_table,
    ks_statistic,
)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_roc(y: np.ndarray, s: np.ndarray, path: Path, title: str = "ROC") -> Path:
    fpr, tpr, _ = roc_curve(y, s)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC={auc(y, s):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="FPR", ylabel="TPR", title=title)
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_ks(y: np.ndarray, s: np.ndarray, path: Path, title: str = "KS") -> Path:
    order = np.argsort(-np.asarray(s))
    ys = np.asarray(y)[order]
    cum_pos = np.cumsum(ys) / max(ys.sum(), 1)
    cum_neg = np.cumsum(1 - ys) / max((1 - ys).sum(), 1)
    x = np.arange(1, len(ys) + 1) / len(ys)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, cum_pos, label="Fugados (acum)")
    ax.plot(x, cum_neg, label="No fugados (acum)")
    i = int(np.argmax(cum_pos - cum_neg))
    ax.vlines(
        x[i],
        cum_neg[i],
        cum_pos[i],
        colors="red",
        linestyles="--",
        label=f"KS={ks_statistic(y, s):.3f}",
    )
    ax.set(
        xlabel="Fraccion de poblacion (ordenada por score)",
        ylabel="Proporcion acumulada",
        title=title,
    )
    ax.legend()
    return _save(fig, path)


def plot_gain_lift(
    y: np.ndarray, s: np.ndarray, path: Path, title: str = "Ganancia / Lift"
) -> Path:
    g = gains_table(y, s)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(np.r_[0, g["decil"] * 10], np.r_[0, g["captura_acum"]], marker="o", label="Modelo")
    ax1.plot([0, 100], [0, 1], "--", color="grey", label="Aleatorio")
    ax1.set(xlabel="% poblacion contactada", ylabel="% fugados capturados", title="Ganancia")
    ax1.legend()
    ax2.bar(g["decil"], g["lift"], color="tab:orange")
    ax2.axhline(1, color="grey", linestyle="--")
    ax2.set(xlabel="Decil (1 = mayor riesgo)", ylabel="Lift", title="Lift por decil")
    fig.suptitle(title)
    return _save(fig, path)


def plot_confusion(y: np.ndarray, s: np.ndarray, top_pct: float, path: Path) -> Path:
    """Matriz de confusion contactando el top `top_pct`% de mayor score."""
    cm = confusion(y, s, top_pct)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No contacta", "Contacta"],
        yticklabels=["No fuga", "Fuga"],
        xlabel=f"Decision (top {top_pct:g} %)",
        ylabel="Real",
        title=f"Matriz de confusion (top {top_pct:g} %)",
    )
    return _save(fig, path)


def plot_calibration(
    y: np.ndarray, scores: dict[str, np.ndarray], path: Path, n_bins: int = 10
) -> Path:
    """Curva de confiabilidad: prob. media predicha vs tasa real (bins de igual frecuencia)."""
    fig, ax = plt.subplots(figsize=(5, 5))
    hi = 0.0
    for name, s in scores.items():
        t = calibration_table(y, s, n_bins)
        ece = expected_calibration_error(y, s, n_bins)
        ax.plot(t["prob_media"], t["tasa_real"], marker="o", label=f"{name} (ECE={ece:.3f})")
        hi = max(hi, float(t["prob_media"].max()), float(t["tasa_real"].max()))
    hi = min(1.0, hi * 1.05 + 1e-3)
    ax.plot([0, hi], [0, hi], "--", color="grey", label="Perfecta")
    ax.set(xlabel="Probabilidad media predicha", ylabel="Tasa de fuga real", title="Calibracion")
    ax.legend(loc="upper left")
    return _save(fig, path)


def plot_feature_importance(importance: pd.Series, path: Path, top_n: int = 25) -> Path:
    top = importance.sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.28 * len(top))))
    ax.barh(top.index, top.values)
    ax.set(title=f"Top {len(top)} variables", xlabel="Importancia")
    return _save(fig, path)


def plot_score_hist(scores: dict[str, np.ndarray], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, s in scores.items():
        ax.hist(s, bins=50, alpha=0.5, density=True, label=name)
    ax.set(xlabel="Probabilidad de fuga", ylabel="Densidad", title="Distribucion de scores")
    ax.legend()
    return _save(fig, path)
