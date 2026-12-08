"""API REST de scoring online: GET /health, GET /model-info, POST /predict."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from attrition.batch import assign_segment
from attrition.config import Settings, load_config
from attrition.features import model_features
from attrition.logging_utils import get_logger, setup_logging
from attrition.offers import suggest_offer
from attrition.serving.metrics import emit_prediction_metrics
from attrition.serving.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

log = get_logger("attrition.api")


class ModelService:
    """Carga perezosa y cacheada del modelo desde el registry: `models:/<name>/<version>` si
    MODEL_VERSION esta definida (despliegue via Git + canary), si no `models:/<name>@<alias>`."""

    def __init__(
        self,
        settings: Settings,
        loader: Callable[[Settings], tuple[Any, dict[str, Any]]] | None = None,
    ) -> None:
        self.settings = settings
        self._loader = loader
        self._lock = threading.Lock()
        self._model: Any = None
        self._meta: dict[str, Any] | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def meta(self) -> dict[str, Any]:
        return dict(self._meta or {})

    def get(self) -> tuple[Any, dict[str, Any]]:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    loader = self._loader
                    if loader is None:
                        from attrition.registry import load_serving_model

                        loader = load_serving_model
                    self._model, self._meta = loader(self.settings)
        return self._model, dict(self._meta or {})

    def reset(self) -> None:
        with self._lock:
            self._model, self._meta = None, None


def _to_frames(req: PredictRequest) -> tuple[pd.DataFrame, pd.DataFrame]:
    cliente = req.cliente.model_dump()
    clientes = pd.DataFrame([cliente])
    reqs = pd.DataFrame(
        [
            {**r.model_dump(), "ID_CORRELATIVO": cliente["ID_CORRELATIVO"]}
            for r in req.requerimientos
        ]
    )
    return clientes, reqs


def create_app(settings: Settings | None = None, service: ModelService | None = None) -> FastAPI:
    setup_logging()
    app = FastAPI(
        title="UTEC Bank - Attrition API",
        version="1.0.0",
        description="Probabilidad de fuga de clientes + oferta de retencion sugerida",
    )
    state: dict[str, Any] = {"settings": settings, "service": service}

    def get_settings() -> Settings:
        if state["settings"] is None:
            state["settings"] = load_config()
        return state["settings"]

    def get_service() -> ModelService:
        if state["service"] is None:
            state["service"] = ModelService(get_settings())
        return state["service"]

    app.state.get_service = get_service
    app.state.get_settings = get_settings

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable) -> Any:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            log.info(
                "request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
            )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Entrada invalida",
                "errors": errors,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        # No fuerza la carga del modelo (barato en cold start). `model_target` es lo que esta
        # configurado (permite ver el reparto del canary); `model_version` solo si ya cargo.
        from attrition.registry import serving_model_uri

        svc = state["service"]
        loaded = bool(svc and svc.loaded)
        return HealthResponse(
            status="ok",
            model_loaded=loaded,
            model_target=serving_model_uri(get_settings()),
            model_version=str(svc.meta.get("model_version")) if loaded else None,
        )

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        model, meta = _load_or_503(get_service())
        n_features = getattr(model, "n_features_in_", None)
        return ModelInfoResponse(
            n_features=n_features,
            **{
                k: meta.get(k)
                for k in ("model_name", "model_alias", "model_version", "run_id", "model_uri")
            },
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        cfg = get_settings()
        model, meta = _load_or_503(get_service())
        clientes, reqs = _to_frames(payload)
        try:
            X = model_features(clientes, reqs, cfg.features, cfg.data, model)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"No se pudo construir features: {exc}"
            ) from exc
        prob = float(model.predict_proba(X)[:, 1][0])
        segment = str(assign_segment([prob], cfg.scoring)[0])
        row = {**payload.cliente.model_dump(), **X.iloc[0].to_dict()}
        offer, rule = suggest_offer(row, segment, cfg.offers)
        # Metrica de calidad para el canary (EMF a stdout; solo activa en Lambda por defecto).
        emit_prediction_metrics(
            [prob],
            [segment],
            meta.get("model_version"),
            properties={"request_id": request.state.request_id},
        )
        return PredictResponse(
            id_cliente=payload.cliente.ID_CORRELATIVO,
            probabilidad_fuga=round(prob, 6),
            segmento_riesgo=segment,
            oferta_retencion_sugerida=offer,
            regla_oferta=rule,
            version_modelo=str(meta.get("model_version")),
            model_alias=meta.get("model_alias"),
            request_id=request.state.request_id,
        )

    return app


def _load_or_503(service: ModelService) -> tuple[Any, dict[str, Any]]:
    try:
        return service.get()
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # registry caido, credenciales, etc.
        log.exception("error cargando modelo")
        raise HTTPException(status_code=503, detail=f"Modelo no disponible: {exc}") from exc


app = create_app()
