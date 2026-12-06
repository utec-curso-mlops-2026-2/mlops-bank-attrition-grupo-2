"""Metricas de calidad del modelo online en CloudWatch Embedded Metric Format (EMF).

Cada /predict exitoso imprime en stdout UNA linea JSON con formato EMF. En Lambda, CloudWatch Logs
la convierte en metricas de forma asincrona: no hay llamada a `put_metric_data`, ni boto3, ni
latencia agregada al request.

Metricas (namespace `UTEC/BankAttrition/Online`, dimension `ModelVersion`):
- `HighRisk`: 1 si la prediccion cae en el segmento "alto" (prob >= scoring.segments.alto), si no 0.
  Su promedio por minuto es la TASA de alto riesgo, que la alarma `ModelHighRiskAlarm` del stack
  online compara contra `max_high_risk_rate` (config/model.json) durante el canary.
- `Probability`: probabilidad de fuga predicha.

Activacion (env `PREDICTION_METRICS_ENABLED`): por defecto ON solo dentro de Lambda (existe
`AWS_LAMBDA_FUNCTION_NAME`) y OFF en tests / `make serve` / docker-compose. `true`/`false`
explicito sobreescribe la deteccion.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Sequence
from typing import Any, TextIO

DEFAULT_NAMESPACE = "UTEC/BankAttrition/Online"
HIGH_RISK_SEGMENT = "alto"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def metrics_enabled(env: dict[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    flag = env.get("PREDICTION_METRICS_ENABLED", "").strip().lower()
    if flag in _TRUE:
        return True
    if flag in _FALSE:
        return False
    return bool(env.get("AWS_LAMBDA_FUNCTION_NAME"))


def metrics_namespace(env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return env.get("PREDICTION_METRICS_NAMESPACE") or DEFAULT_NAMESPACE


def build_emf_record(
    probabilities: Sequence[float],
    segments: Sequence[str],
    model_version: str | None,
    namespace: str = DEFAULT_NAMESPACE,
    timestamp_ms: int | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Documento EMF con una o varias predicciones del mismo request.

    Una prediccion -> valores escalares; varias -> arrays (EMF admite hasta 100 valores por
    metrica y CloudWatch cuenta cada valor como una muestra, asi `SampleCount` = n predicciones).
    """
    if len(probabilities) != len(segments):
        raise ValueError("probabilities y segments deben tener el mismo largo")
    if not probabilities:
        raise ValueError("se requiere al menos una prediccion")
    if len(probabilities) > 100:
        raise ValueError("EMF admite como maximo 100 valores por metrica en un registro")
    high = [1 if s == HIGH_RISK_SEGMENT else 0 for s in segments]
    probs = [round(float(p), 6) for p in probabilities]
    single = len(probs) == 1
    record: dict[str, Any] = {
        **(properties or {}),
        "_aws": {
            "Timestamp": int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms),
            "CloudWatchMetrics": [
                {
                    "Namespace": namespace,
                    "Dimensions": [["ModelVersion"]],
                    "Metrics": [
                        {"Name": "HighRisk", "Unit": "None"},
                        {"Name": "Probability", "Unit": "None"},
                    ],
                }
            ],
        },
        "ModelVersion": str(model_version) if model_version not in (None, "") else "unknown",
        "HighRisk": high[0] if single else high,
        "Probability": probs[0] if single else probs,
    }
    return record


def emit_prediction_metrics(
    probabilities: Sequence[float],
    segments: Sequence[str],
    model_version: str | None,
    properties: dict[str, Any] | None = None,
    stream: TextIO | None = None,
) -> dict[str, Any] | None:
    """Imprime el registro EMF (una linea JSON) si las metricas estan activas. Nunca lanza."""
    if not metrics_enabled():
        return None
    try:
        record = build_emf_record(
            probabilities,
            segments,
            model_version,
            namespace=metrics_namespace(),
            properties=properties,
        )
        out = stream or sys.stdout
        out.write(json.dumps(record, separators=(",", ":")) + "\n")
        out.flush()
        return record
    except Exception:  # una metrica nunca debe romper una prediccion
        return None
