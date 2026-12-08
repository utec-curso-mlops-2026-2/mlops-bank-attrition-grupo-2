"""Monitoreo de drift: PSI por variable y del score, con semaforo configurable."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from attrition.config import MonitoringConfig
from attrition.logging_utils import get_logger

log = get_logger(__name__)

STATUS_ESTABLE, STATUS_ALERTA, STATUS_CRITICO = "estable", "alerta", "critico"


def psi_from_proportions(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """PSI = sum((a - e) * ln(a / e)) con suavizado `eps` para bins vacios."""
    e = np.clip(np.asarray(expected, dtype="float64"), eps, None)
    a = np.clip(np.asarray(actual, dtype="float64"), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_bin_edges(values: pd.Series | np.ndarray, n_bins: int) -> list[float]:
    """Cortes por cuantiles de la referencia (train). Extremos abiertos (-inf, +inf)."""
    v = pd.Series(values, dtype="float64").dropna().to_numpy()
    if v.size == 0:
        return [-np.inf, np.inf]
    inner = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return [-np.inf, *inner.tolist(), np.inf]


def numeric_proportions(values: pd.Series | np.ndarray, edges: list[float]) -> list[float]:
    """Proporcion por bin; el ultimo elemento es la proporcion de nulos."""
    s = pd.Series(values, dtype="float64")
    n = max(len(s), 1)
    counts = np.histogram(s.dropna().to_numpy(), bins=np.asarray(edges))[0]
    return [*(counts / n).tolist(), float(s.isna().sum() / n)]


def categorical_proportions(values: pd.Series, categories: list[str]) -> list[float]:
    """Proporcion por categoria de referencia + bucket `__otros__` (no vistas) + nulos."""
    s = pd.Series(values).astype("object")
    n = max(len(s), 1)
    known = [float((s == c).sum() / n) for c in categories]
    nulls = float(s.isna().sum() / n)
    other = max(0.0, 1.0 - sum(known) - nulls)
    return [*known, other, nulls]


def build_reference(
    features: pd.DataFrame, categorical: list[str], scores: np.ndarray | None, n_bins: int
) -> dict[str, Any]:
    """Perfil de referencia (train) serializable a JSON: bins + proporciones esperadas."""
    variables: dict[str, Any] = {}
    for col in features.columns:
        if col in categorical:
            cats = sorted(features[col].dropna().astype(str).unique().tolist())
            variables[col] = {
                "type": "categorical",
                "categories": cats,
                "expected": categorical_proportions(features[col], cats),
            }
        else:
            edges = numeric_bin_edges(features[col], n_bins)
            variables[col] = {
                "type": "numeric",
                "edges": edges,
                "expected": numeric_proportions(features[col], edges),
            }
    ref: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "n_rows": len(features),
        "variables": variables,
    }
    if scores is not None:
        edges = numeric_bin_edges(scores, n_bins)
        ref["score"] = {
            "type": "numeric",
            "edges": edges,
            "expected": numeric_proportions(scores, edges),
        }
    return ref


def psi_for_variable(spec: dict[str, Any], values: pd.Series | np.ndarray, eps: float) -> float:
    if spec["type"] == "categorical":
        actual = categorical_proportions(pd.Series(values), spec["categories"])
    else:
        actual = numeric_proportions(values, spec["edges"])
    return psi_from_proportions(spec["expected"], actual, eps)


def classify_psi(psi: float, mcfg: MonitoringConfig) -> str:
    th = mcfg.psi_thresholds
    if psi < th.alerta:
        return STATUS_ESTABLE
    if psi <= th.critico:
        return STATUS_ALERTA
    return STATUS_CRITICO


def drift_report(
    reference: dict[str, Any],
    current: pd.DataFrame,
    current_scores: np.ndarray | None,
    mcfg: MonitoringConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calcula PSI de cada variable (y del score) frente a la referencia.

    Devuelve (tabla ordenada por PSI desc, resumen).
    """
    rows = []
    for name, spec in reference["variables"].items():
        if name not in current.columns:
            log.warning("variable de referencia ausente en datos actuales", extra={"var": name})
            continue
        psi = psi_for_variable(spec, current[name], mcfg.epsilon)
        rows.append({"variable": name, "tipo": spec["type"], "psi": psi})
    if current_scores is not None and "score" in reference:
        psi = psi_for_variable(reference["score"], current_scores, mcfg.epsilon)
        rows.append({"variable": "__score__", "tipo": "score", "psi": psi})
    table = pd.DataFrame(rows, columns=["variable", "tipo", "psi"])
    table["estado"] = table["psi"].map(lambda p: classify_psi(p, mcfg))
    table = table.sort_values("psi", ascending=False, kind="mergesort").reset_index(drop=True)

    feats = table[table["tipo"] != "score"]
    score_row = table[table["tipo"] == "score"]
    summary = {
        "n_variables": int(len(feats)),
        "max_psi": float(feats["psi"].max()) if len(feats) else 0.0,
        "n_estable": int((feats["estado"] == STATUS_ESTABLE).sum()),
        "n_alerta": int((feats["estado"] == STATUS_ALERTA).sum()),
        "n_critico": int((feats["estado"] == STATUS_CRITICO).sum()),
        "score_psi": float(score_row["psi"].iloc[0]) if len(score_row) else None,
        "score_estado": score_row["estado"].iloc[0] if len(score_row) else None,
        "thresholds": mcfg.psi_thresholds.model_dump(),
        "top_variables": feats.head(mcfg.top_n_report).to_dict(orient="records"),
    }
    summary["estado_global"] = (
        STATUS_CRITICO
        if summary["n_critico"] or summary["score_estado"] == STATUS_CRITICO
        else STATUS_ALERTA
        if summary["n_alerta"] or summary["score_estado"] == STATUS_ALERTA
        else STATUS_ESTABLE
    )
    return table, summary


_COLORS = {STATUS_ESTABLE: "#2e7d32", STATUS_ALERTA: "#f9a825", STATUS_CRITICO: "#c62828"}


def render_html(table: pd.DataFrame, summary: dict[str, Any], title: str) -> str:
    """Reporte HTML simple con semaforo."""
    rows = "\n".join(
        f"<tr><td>{r.variable}</td><td>{r.tipo}</td><td>{r.psi:.4f}</td>"
        f"<td style='color:white;background:{_COLORS[r.estado]}'>{r.estado}</td></tr>"
        for r in table.itertuples()
    )
    score = summary.get("score_psi")
    score_txt = f"{score:.4f} ({summary['score_estado']})" if score is not None else "n/a"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:sans-serif;margin:24px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:4px 8px}}</style></head><body>
<h1>{title}</h1>
<p><b>Estado global:</b> {summary["estado_global"]} | <b>PSI score:</b> {score_txt} |
<b>max PSI variables:</b> {summary["max_psi"]:.4f} | estable={summary["n_estable"]},
alerta={summary["n_alerta"]}, critico={summary["n_critico"]}</p>
<p>Umbrales: &lt;{summary["thresholds"]["alerta"]} estable,
{summary["thresholds"]["alerta"]}-{summary["thresholds"]["critico"]} alerta,
&gt;{summary["thresholds"]["critico"]} critico</p>
<table><tr><th>Variable</th><th>Tipo</th><th>PSI</th><th>Estado</th></tr>
{rows}</table></body></html>"""


def publish_cloudwatch(
    summary: dict[str, Any],
    mcfg: MonitoringConfig,
    period: str,
    model_name: str,
    region: str,
    model_version: str | None = None,
) -> bool:
    """Publica max_psi / n_critico / score_psi en CloudWatch (solo si esta habilitado).

    Las series con dimensiones (ModelName, Period) alimentan la alarma de drift; si se conoce la
    version del modelo se publica ademas `max_psi` con (ModelName, Period, ModelVersion) como
    evidencia de que version puntuo (serie aparte: no altera la alarma)."""
    if not mcfg.cloudwatch.enabled:
        return False
    import boto3

    dims = [{"Name": "ModelName", "Value": model_name}, {"Name": "Period", "Value": period}]
    data = [
        {"MetricName": "max_psi", "Value": summary["max_psi"], "Dimensions": dims},
        {"MetricName": "n_variables_criticas", "Value": summary["n_critico"], "Dimensions": dims},
    ]
    if summary.get("score_psi") is not None:
        data.append({"MetricName": "score_psi", "Value": summary["score_psi"], "Dimensions": dims})
    if model_version:
        vdims = [*dims, {"Name": "ModelVersion", "Value": str(model_version)}]
        data.append({"MetricName": "max_psi", "Value": summary["max_psi"], "Dimensions": vdims})
    boto3.client("cloudwatch", region_name=region).put_metric_data(
        Namespace=mcfg.cloudwatch.namespace, MetricData=data
    )
    log.info("metricas de drift publicadas en CloudWatch", extra={"period": period})
    return True
