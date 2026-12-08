"""Pre-calentamiento del modelo en una invocacion directa de la Lambda (sin API Gateway).

Lo usa el hook BeforeAllowTraffic de CodeDeploy (`attrition.serving.prewarm_hook`): invoca la
version NUEVA con `{"warmup": true}` antes de que reciba trafico del alias `live`.

La carga del modelo (descarga desde MLflow) puede tardar mas que el timeout de la Lambda (29 s) en
un cold start. Si una invocacion llega al timeout, Lambda reinicia el entorno y se pierde lo
avanzado. Por eso la carga corre en un hilo y la invocacion solo espera hasta `budget_s` (lo que le
queda de tiempo menos un margen): si el modelo aun no cargo responde `model_loaded: false` SIN
timeout y el hook vuelve a invocar; la siguiente invocacion al mismo entorno sigue esperando el
mismo hilo (Lambda congela el proceso entre invocaciones, no lo mata).
"""

from __future__ import annotations

import threading
import time
from typing import Any

from attrition.logging_utils import get_logger

log = get_logger("attrition.warmup")


class ModelWarmer:
    """Carga el modelo de un `ModelService` en segundo plano y espera como maximo `budget_s`."""

    def __init__(self, service: Any) -> None:
        self.service = service
        self._guard = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    def _load(self) -> None:
        try:
            self.service.get()
        except Exception as exc:  # registry caido, credenciales, etc.: lo reporta el warmup
            log.exception("warmup: error cargando el modelo")
            self._error = f"{type(exc).__name__}: {exc}"

    def warm(self, budget_s: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._guard:
            if not self.service.loaded and (self._thread is None or not self._thread.is_alive()):
                self._error = None
                self._thread = threading.Thread(target=self._load, name="model-warmup", daemon=True)
                self._thread.start()
            thread = self._thread
        if thread is not None and not self.service.loaded:
            thread.join(timeout=max(0.0, budget_s))
        loaded = bool(self.service.loaded)
        meta = self.service.meta if loaded else {}
        result = {
            "warmup": True,
            "model_loaded": loaded,
            "model_version": str(meta["model_version"]) if meta.get("model_version") else None,
            "loading": bool(thread is not None and thread.is_alive()),
            "error": None if loaded else self._error,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        log.info("warmup", extra=result)
        return result


def budget_from_context(context: Any, margin_s: float = 3.0, default_s: float = 20.0) -> float:
    """Segundos que puede esperar la invocacion sin llegar al timeout de la Lambda."""
    get_remaining = getattr(context, "get_remaining_time_in_millis", None)
    if not callable(get_remaining):
        return default_s
    try:
        return max(0.0, float(get_remaining()) / 1000.0 - margin_s)
    except (TypeError, ValueError):
        return default_s
