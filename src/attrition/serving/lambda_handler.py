"""Handler AWS Lambda: API Gateway via Mangum + invocacion directa de pre-calentamiento.

- Eventos de API Gateway (HTTP API v2) -> FastAPI (Mangum).
- `{"warmup": true}` (invocacion directa, p.ej. desde el hook BeforeAllowTraffic de CodeDeploy) ->
  carga el modelo sin pasar por la API y responde `{"model_loaded": ..., "model_version": ...}`.
  No emite metricas de prediccion (no ensucia la alarma de calidad del canary).
"""

from __future__ import annotations

from typing import Any

from mangum import Mangum

from attrition.serving.app import app
from attrition.serving.warmup import ModelWarmer, budget_from_context

_mangum = Mangum(app, lifespan="off")
_warmer: ModelWarmer | None = None


def is_warmup_event(event: Any) -> bool:
    return isinstance(event, dict) and event.get("warmup") is True


def warmup(event: dict[str, Any], context: Any) -> dict[str, Any]:
    global _warmer
    if _warmer is None:
        _warmer = ModelWarmer(app.state.get_service())
    budget = budget_from_context(context)
    max_wait = event.get("max_wait_s")
    if isinstance(max_wait, int | float) and max_wait >= 0:
        budget = min(budget, float(max_wait))
    return _warmer.warm(budget)


def handler(event: Any, context: Any) -> Any:
    if is_warmup_event(event):
        return warmup(event, context)
    return _mangum(event, context)
