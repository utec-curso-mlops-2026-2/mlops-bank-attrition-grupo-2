"""Metricas de negocio y estadisticas para scoring de riesgo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return 2.0 * auc(y_true, y_score) - 1.0


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """KS = max |F_pos(s) - F_neg(s)| sobre los umbrales de score."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype="float64")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    if n_pos == 0 or n_neg == 0:
        return 0.0
    cum_pos = np.cumsum(y_sorted) / n_pos
    cum_neg = np.cumsum(1 - y_sorted) / n_neg
    # evaluar solo en cambios de score (empates se tratan en bloque)
    last_of_block = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    return float(np.max(np.abs(cum_pos - cum_neg)[last_of_block]))


def capture_and_lift(
    y_true: np.ndarray, y_score: np.ndarray, top_pct: float
) -> tuple[float, float]:
    """(% de fugados capturados, lift) en el top `top_pct`% de mayor score."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype="float64")
    n_top = max(1, int(np.ceil(len(y) * top_pct / 100.0)))
    top = np.argsort(-s, kind="mergesort")[:n_top]
    total_pos = y.sum()
    if total_pos == 0:
        return 0.0, 0.0
    captured = float(y[top].sum() / total_pos)
    lift = float(y[top].mean() / y.mean())
    return captured, lift


def threshold_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> dict[str, float]:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def evaluate(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float, lift_percentiles: list[int]
) -> dict[str, float]:
    """Diccionario plano con todas las metricas de clasificacion y negocio."""
    out = {
        "auc": auc(y_true, y_score),
        "gini": gini(y_true, y_score),
        "ks": ks_statistic(y_true, y_score),
        "base_rate": float(np.mean(y_true)),
    }
    for p in lift_percentiles:
        captured, lift = capture_and_lift(y_true, y_score, p)
        out[f"capture_top{p}"] = captured
        out[f"lift_top{p}"] = lift
    out.update(threshold_metrics(y_true, y_score, threshold))
    return out


def confusion(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> np.ndarray:
    return confusion_matrix(y_true, (np.asarray(y_score) >= threshold).astype(int), labels=[0, 1])


def gains_table(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Tabla de ganancia/lift por decil (decil 1 = mayor score)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score, dtype="float64")})
    df = df.sort_values("s", ascending=False, kind="mergesort").reset_index(drop=True)
    df["decil"] = (np.arange(len(df)) * n_bins // len(df)) + 1
    g = df.groupby("decil").agg(
        n=("y", "size"), churners=("y", "sum"), score_min=("s", "min"), score_max=("s", "max")
    )
    g["tasa"] = g["churners"] / g["n"]
    g["captura_acum"] = g["churners"].cumsum() / max(df["y"].sum(), 1)
    g["lift"] = g["tasa"] / max(df["y"].mean(), 1e-12)
    g["lift_acum"] = (g["churners"].cumsum() / g["n"].cumsum()) / max(df["y"].mean(), 1e-12)
    return g.reset_index()


def score_distribution_stats(scores: np.ndarray, prefix: str = "") -> dict[str, float]:
    s = np.asarray(scores, dtype="float64")
    stats = {"mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max()}
    for q in (10, 25, 50, 75, 90, 99):
        stats[f"p{q}"] = float(np.percentile(s, q))
    return {f"{prefix}{k}": float(v) for k, v in stats.items()}
