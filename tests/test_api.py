import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from attrition.serving.app import ModelService, create_app

from .conftest import ROOT


class FakeModel:
    n_features_in_ = 150

    def __init__(self, p: float = 0.8):
        self.p = p
        self.seen = None

    def predict_proba(self, X):
        self.seen = X
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


META = {
    "model_name": "bank-attrition",
    "model_alias": "champion",
    "model_version": "7",
    "run_id": "abc",
    "model_uri": "models:/bank-attrition@champion",
}


@pytest.fixture
def request_body():
    return json.loads((ROOT / "examples" / "request.json").read_text())


def _client(cfg, model=None, loader=None):
    model = model or FakeModel()
    svc = ModelService(cfg, loader=loader or (lambda s: (model, META)))
    return TestClient(create_app(settings=cfg, service=svc)), model, svc


def test_health_does_not_load_model(cfg):
    client, _, svc = _client(cfg)
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {
        "status": "ok",
        "model_loaded": False,
        "model_target": "models:/bank-attrition@champion",
        "model_version": None,
    }
    assert not svc.loaded


def test_health_reports_pinned_version_after_load(cfg, request_body):
    pinned = cfg.model_copy(
        update={"registry": cfg.registry.model_copy(update={"serving_version": "3"})}
    )
    uri = "models:/bank-attrition/3"
    meta = {**META, "model_alias": None, "model_version": "3", "model_uri": uri}
    svc = ModelService(pinned, loader=lambda s: (FakeModel(), meta))
    client = TestClient(create_app(settings=pinned, service=svc))
    assert client.get("/health").json()["model_target"] == "models:/bank-attrition/3"
    r = client.post("/predict", json=request_body)
    assert r.status_code == 200, r.text
    assert r.json()["version_modelo"] == "3" and r.json()["model_alias"] is None
    health = client.get("/health").json()
    assert health["model_loaded"] is True and health["model_version"] == "3"
    info = client.get("/model-info").json()
    assert info["model_uri"] == "models:/bank-attrition/3" and info["model_alias"] is None


def test_model_info(cfg):
    client, _, _ = _client(cfg)
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["model_version"] == "7" and r.json()["n_features"] == 150


def test_predict_ok(cfg, request_body):
    client, model, svc = _client(cfg)
    r = client.post("/predict", json=request_body, headers={"x-request-id": "rid-1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["id_cliente"] == request_body["cliente"]["ID_CORRELATIVO"]
    assert body["probabilidad_fuga"] == pytest.approx(0.8)
    assert body["segmento_riesgo"] == "alto"
    assert body["version_modelo"] == "7" and body["model_alias"] == "champion"
    assert body["request_id"] == "rid-1" and r.headers["x-request-id"] == "rid-1"
    assert body["oferta_retencion_sugerida"]
    assert model.seen.shape[0] == 1 and "req_n_total" in model.seen.columns
    assert svc.loaded


def test_predict_low_risk_no_offer(cfg, request_body):
    client, _, _ = _client(cfg, model=FakeModel(0.01))
    body = client.post("/predict", json=request_body).json()
    assert body["segmento_riesgo"] == "bajo"
    assert body["oferta_retencion_sugerida"] == cfg.offers.default


def test_predict_without_requerimientos(cfg, request_body):
    client, model, _ = _client(cfg)
    request_body["requerimientos"] = []
    assert client.post("/predict", json=request_body).status_code == 200
    assert model.seen["req_n_total"].iloc[0] == 0


def test_predict_validation_422(cfg, request_body):
    client, _, _ = _client(cfg)
    request_body["cliente"]["CAMPO_RARO"] = 1
    r = client.post("/predict", json=request_body)
    assert r.status_code == 422
    assert r.json()["detail"] == "Entrada invalida" and r.json()["errors"]


def test_predict_503_when_model_missing(cfg, request_body):
    def loader(_):
        raise LookupError("No existe el modelo")

    client, _, _ = _client(cfg, loader=loader)
    assert client.post("/predict", json=request_body).status_code == 503
    assert client.get("/model-info").status_code == 503


def test_predict_503_on_registry_error(cfg):
    def loader(_):
        raise RuntimeError("registry caido")

    client, _, _ = _client(cfg, loader=loader)
    assert client.get("/model-info").status_code == 503


def test_predict_400_on_feature_error(cfg, request_body, monkeypatch):
    import attrition.serving.app as app_mod

    def boom(*a, **k):
        raise ValueError("x")

    monkeypatch.setattr(app_mod, "model_features", boom)
    client, _, _ = _client(cfg)
    assert client.post("/predict", json=request_body).status_code == 400


def test_service_cache_and_reset(cfg):
    calls = []
    svc = ModelService(cfg, loader=lambda s: (calls.append(1) or FakeModel(), META))
    svc.get()
    svc.get()
    assert len(calls) == 1
    svc.reset()
    assert not svc.loaded


def test_lambda_handler_importable():
    from attrition.serving import lambda_handler

    assert callable(lambda_handler.handler)
