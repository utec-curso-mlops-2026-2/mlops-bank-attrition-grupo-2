"""Metricas de negocio y estadisticas para scoring de riesgo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score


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


def top_mask(y_score: np.ndarray, top_pct: float) -> np.ndarray:
    """Mascara booleana del top `top_pct`% de mayor score (empates por orden, determinista).

    Es la regla de decision del negocio: contactar a una fraccion fija de la cartera. Con una
    tasa de fuga ~15 % un umbral fijo (p.ej. 0.5) no tiene sentido operativo.
    """
    s = np.asarray(y_score, dtype="float64")
    n_top = max(1, int(np.ceil(len(s) * top_pct / 100.0)))
    mask = np.zeros(len(s), dtype=bool)
    mask[np.argsort(-s, kind="mergesort")[:n_top]] = True
    return mask


def topk_metrics(y_true: np.ndarray, y_score: np.ndarray, top_pct: float) -> dict[str, float]:
    """Precision / recall / F1 al contactar el top `top_pct`% y el score de corte resultante."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype="float64")
    mask = top_mask(s, top_pct)
    tp = float(y[mask].sum())
    n_pos = float(y.sum())
    precision = tp / mask.sum()
    recall = tp / n_pos if n_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p = int(top_pct) if float(top_pct).is_integer() else top_pct
    return {
        f"precision_top{p}": float(precision),
        f"recall_top{p}": float(recall),
        f"f1_top{p}": float(f1),
        f"score_cutoff_top{p}": float(s[mask].min()),
    }


def brier(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(brier_score_loss(np.asarray(y_true), np.asarray(y_score, dtype="float64")))


def calibration_table(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Probabilidad media predicha vs tasa observada por bin de igual frecuencia (cuantiles)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score, dtype="float64")})
    df = df.sort_values("s", kind="mergesort").reset_index(drop=True)
    df["bin"] = np.arange(len(df)) * n_bins // max(len(df), 1)
    return (
        df.groupby("bin")
        .agg(n=("y", "size"), prob_media=("s", "mean"), tasa_real=("y", "mean"))
        .reset_index()
    )


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> float:
    """ECE = sum_b (n_b / n) * |prob_media_b - tasa_real_b| (bins de igual frecuencia)."""
    t = calibration_table(y_true, y_score, n_bins)
    if t.empty:
        return 0.0
    return float((t["n"] * (t["prob_media"] - t["tasa_real"]).abs()).sum() / t["n"].sum())


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    contact_pct: float,
    lift_percentiles: list[int],
    calibration_bins: int = 10,
) -> dict[str, float]:
    """Diccionario plano con metricas de ranking, negocio (top k %) y calibracion."""
    out = {
        "auc": auc(y_true, y_score),
        "gini": gini(y_true, y_score),
        "ks": ks_statistic(y_true, y_score),
        "base_rate": float(np.mean(y_true)),
        "mean_score": float(np.mean(y_score)),
        "brier": brier(y_true, y_score),
        "ece": expected_calibration_error(y_true, y_score, calibration_bins),
    }
    for p in lift_percentiles:
        captured, lift = capture_and_lift(y_true, y_score, p)
        out[f"capture_top{p}"] = captured
        out[f"lift_top{p}"] = lift
    out.update(topk_metrics(y_true, y_score, contact_pct))
    return out


def confusion(y_true: np.ndarray, y_score: np.ndarray, top_pct: float) -> np.ndarray:
    """Matriz de confusion si se contacta (predice fuga) el top `top_pct`% de mayor score."""
    return confusion_matrix(y_true, top_mask(y_score, top_pct).astype(int), labels=[0, 1])


def segment_table(y_true: np.ndarray, segments: np.ndarray) -> pd.DataFrame:
    """Peso y tasa de fuga real por segmento de riesgo (valida los umbrales absolutos)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "seg": np.asarray(segments)})
    g = df.groupby("seg").agg(n=("y", "size"), tasa_real=("y", "mean"))
    g["pct"] = g["n"] / len(df)
    return g.reset_index()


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
