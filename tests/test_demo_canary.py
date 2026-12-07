"""Logica pura de las herramientas de la demo del canary (scripts/). Sin AWS ni MLflow remoto."""

from __future__ import annotations

import datetime as dt
import importlib.util
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import cloudpickle
import numpy as np
import pytest
from fastapi import FastAPI, Request
from mangum import Mangum

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"demo_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


watch = _load("canary_watch")
demo = _load("canary_demo")
traffic = _load("traffic")
regdemo = _load("register_demo_model")


# ----------------------------------------------------------------- canary_watch
def test_alias_weights_sin_canary():
    assert watch.alias_weights({"FunctionVersion": "12"}) == [("12", 1.0)]


def test_alias_weights_con_canary():
    alias = {"FunctionVersion": "12", "RoutingConfig": {"AdditionalVersionWeights": {"13": 0.1}}}
    assert watch.alias_weights(alias) == [("12", pytest.approx(0.9)), ("13", 0.1)]


def test_model_from_config_env_y_description():
    assert watch.model_from_config({"Environment": {"Variables": {"MODEL_VERSION": "3"}}}) == "3"
    desc = {"Description": "image abc model bank-attrition/2 alias champion"}
    assert watch.model_from_config(desc) == "2"
    alias_only = {"Environment": {"Variables": {"MODEL_VERSION": "", "MODEL_ALIAS": "champion"}}}
    assert watch.model_from_config(alias_only) == "@champion"
    assert watch.model_from_config({}) == "?"


def test_format_routing_traduce_version_lambda_a_modelo():
    models = {"12": "1", "13": "3"}
    out = watch.format_routing([("12", 0.9), ("13", 0.1)], models.__getitem__)
    assert out == "v1 90% / v3 10%"


def test_format_routing_mismo_modelo_distingue_version_lambda():
    out = watch.format_routing([("12", 0.9), ("13", 0.1)], lambda v: "1")
    assert out == "v1 (λ12) 90% / v1 (λ13) 10%"


def test_format_line():
    alarms = {"api-5xx": "OK", "lambda-errors": "OK", "model-high-risk": "ALARM"}
    line = watch.format_line(
        dt.datetime(2026, 12, 10, 19, 42, 5), "InProgress", "v1 90% / v3 10%", alarms, "UPDATE"
    )
    assert line == (
        "19:42:05 · Canary: InProgress · live: v1 90% / v3 10% · api-5xx: OK · "
        "lambda-errors: OK · model-high-risk: ALARM · stack: UPDATE"
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("Succeeded", "promoted"),
        ("Stopped", "rolled_back"),
        ("Failed", "rolled_back"),
        ("InProgress", None),
        ("Created", None),
    ],
)
def test_outcome(status, expected):
    assert watch.outcome({"status": status}) == expected


def test_pick_latest_filtra_por_fecha():
    t = dt.datetime(2026, 12, 10, 19, 0, tzinfo=dt.UTC)
    deps = [
        {"deploymentId": "old", "createTime": t - dt.timedelta(hours=1)},
        {"deploymentId": "new", "createTime": t + dt.timedelta(minutes=1)},
    ]
    assert watch.pick_latest(deps, None)["deploymentId"] == "new"
    assert watch.pick_latest(deps, t)["deploymentId"] == "new"
    assert watch.pick_latest(deps[:1], t) is None


def test_watcher_cachea_modelo_por_version_lambda():
    session = MagicMock()
    lam = session.client.return_value
    lam.get_function_configuration.return_value = {
        "Environment": {"Variables": {"MODEL_VERSION": "3"}}
    }
    w = watch.Watcher(session, "utec-bank-attrition", "prod", "stack")
    assert w.model_of("13") == "3"
    assert w.model_of("13") == "3"
    lam.get_function_configuration.assert_called_once()


# ----------------------------------------------------------------- canary_demo
CURRENT = [
    {"ParameterKey": "ImageTag", "ParameterValue": "abc"},
    {"ParameterKey": "ModelVersion", "ParameterValue": "1"},
    {"ParameterKey": "DeploymentPreference", "ParameterValue": "X"},
    {"ParameterKey": "MaxHighRiskRate", "ParameterValue": "0.22"},
]


def test_build_parameters_reusa_todo_salvo_modelo_y_estrategia():
    params = demo.build_parameters(CURRENT, "3", demo.CANARY_10MIN)
    by_key = {p["ParameterKey"]: p for p in params}
    assert by_key["ImageTag"] == {"ParameterKey": "ImageTag", "UsePreviousValue": True}
    assert by_key["MaxHighRiskRate"]["UsePreviousValue"] is True
    assert by_key["ModelVersion"] == {"ParameterKey": "ModelVersion", "ParameterValue": "3"}
    assert by_key["DeploymentPreference"]["ParameterValue"] == (
        "CodeDeployDefault.LambdaCanary10Percent10Minutes"
    )
    assert len(params) == len(CURRENT)


def test_param_value():
    assert demo.param_value(CURRENT, "ModelVersion") == "1"
    assert demo.param_value(CURRENT, "Nope") is None


def test_predict_event_lo_entiende_mangum():
    app = FastAPI()

    @app.post("/predict")
    async def predict(request: Request):
        return {"echo": (await request.json())["x"], "rid": request.headers["x-request-id"]}

    out = Mangum(app, lifespan="off")(demo.predict_event({"x": 7}), MagicMock())
    assert out["statusCode"] == 200
    assert json.loads(out["body"]) == {"echo": 7, "rid": "canary-prewarm"}


def test_find_new_version_busca_por_model_version():
    lam = MagicMock()
    lam.get_paginator.return_value.paginate.return_value = [
        {
            "Versions": [
                {"Version": "$LATEST", "Environment": {"Variables": {"MODEL_VERSION": "3"}}},
                {"Version": "12", "Environment": {"Variables": {"MODEL_VERSION": "1"}}},
                {"Version": "13", "Environment": {"Variables": {"MODEL_VERSION": "3"}}},
                {"Version": "9", "Environment": {"Variables": {"MODEL_VERSION": "3"}}},
            ]
        }
    ]
    assert demo.find_new_version(lam, "fn", "3", after=12) == "13"
    assert demo.find_new_version(lam, "fn", "4", after=12) is None


def test_canary_demo_no_lanza_si_ya_sirve_la_version(monkeypatch, capsys):
    session = MagicMock()
    cfn = MagicMock()
    cfn.describe_stacks.return_value = {
        "Stacks": [{"StackStatus": "UPDATE_COMPLETE", "Parameters": CURRENT}]
    }
    session.client.side_effect = lambda name: cfn if name == "cloudformation" else MagicMock()
    import boto3

    monkeypatch.setattr(boto3, "Session", lambda **_: session)
    assert demo.main(["--version", "1"]) == 0
    cfn.update_stack.assert_not_called()
    assert "ya sirve" in capsys.readouterr().out


# ----------------------------------------------------------------- traffic --live
def test_format_live_line_ok_y_error():
    body = {"version_modelo": "1", "segmento_riesgo": "alto", "request_id": "rid-1"}
    assert traffic.format_live_line(388, 200, body, 131.2) == (
        "0388 · 200 · modelo v1 · alto  ·   131 ms · rid-1"
    )
    assert traffic.format_live_line(7, 0, {}, 30000) == (
        "0007 ·   0 · sin respuesta · -     · 30000 ms · -"
    )
    assert "modelo -" in traffic.format_live_line(8, 503, {}, 10)


def test_summary_line():
    out = traffic.summary_line(Counter({"1": 90, "3": 10}), Counter({"1": 9, "3": 10}), 0)
    assert out == "v1=90 (90%, alto 10%) | v3=10 (10%, alto 100%) | errores 0"
    assert traffic.summary_line(Counter(), Counter(), 2) == "sin respuestas 200 | errores 2"


def test_run_live_con_send_falso():
    calls = []

    def fake_send(url, body, timeout):
        calls.append(url)
        version = "3" if len(calls) % 2 else "1"
        seg = "alto" if version == "3" else "bajo"
        return 200, {"version_modelo": version, "segmento_riesgo": seg, "request_id": "r"}

    out = io.StringIO()
    stats = traffic.run_live(
        "http://x/predict",
        [{}],
        random.Random(0),
        rate=1000,
        max_requests=6,
        workers=2,
        timeout=1,
        send=fake_send,
        out=out,
        warmup=1,
    )
    assert len(calls) == 6
    assert sum(stats.versions.values()) == 6
    assert stats.high["3"] == stats.versions["3"]
    text = out.getvalue()
    assert text.count("modelo v") == 6
    assert "Total: 6 requests" in text


# ----------------------------------------------------------------- modelo "mala"
class _Base:
    classes_ = np.array([0, 1])
    n_features_in_ = 2

    def predict_proba(self, X):
        p = np.asarray(X, dtype="float64")[:, 0]
        return np.column_stack([1 - p, p])


def test_inflate_lleva_todo_sobre_el_umbral_alto():
    p = np.array([0.0, 0.1, 0.35, 0.9, 1.0])
    out = regdemo.inflate(p, 0.5)
    np.testing.assert_allclose(out, [0.5, 0.55, 0.675, 0.95, 1.0])
    assert (out >= 0.35).all()
    assert (np.diff(out) >= 0).all()  # monotona: no cambia el ranking


def test_inflated_model_interfaz_sklearn():
    model = regdemo.InflatedRiskModel(_Base(), floor=0.5)
    X = np.array([[0.0, 1.0], [0.2, 1.0], [1.0, 1.0]])
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba[:, 1], [0.5, 0.6, 1.0])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.predict(X).tolist() == [1, 1, 1]
    assert model.n_features_in_ == 2
    assert list(model.classes_) == [0, 1]
    with pytest.raises(ValueError):
        regdemo.InflatedRiskModel(_Base(), floor=1.0)


def test_inflated_model_se_deserializa_sin_el_script():
    """Serializado por valor (como al correr el script como __main__): la Lambda no necesita
    el modulo del script para cargarlo."""
    module = sys.modules[regdemo.InflatedRiskModel.__module__]
    cloudpickle.register_pickle_by_value(module)
    try:
        blob = cloudpickle.dumps(regdemo.InflatedRiskModel(_Base(), floor=0.5))
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    saved = sys.modules.pop(module.__name__)
    try:
        loaded = cloudpickle.loads(blob)
        np.testing.assert_allclose(loaded.predict_proba(np.array([[0.4, 0]]))[:, 1], [0.7])
    finally:
        sys.modules[module.__name__] = saved


def test_build_tags_y_descripcion():
    src = {
        "model_type": "hgb",
        "test_auc": "0.84",
        "validation_status": "passed",
        "promoted_to": "champion",
        "git_commit": "abc",
    }
    good = regdemo.build_tags("buena", "1", src, 0.5)
    assert good["demo"] == "buena" and good["test_auc"] == "0.84"
    assert "promoted_to" not in good and good["validation_status"] == "demo"
    bad = regdemo.build_tags("mala", "1", src, 0.5)
    assert bad["demo"] == "mala" and "test_auc" not in bad
    assert bad["demo_distortion"] == "p' = 0.5 + 0.5 * p"
    assert bad["model_type"] == "demo_inflated(hgb)"
    assert "v1" in regdemo.build_description("mala", "1", 0.5)
    assert "Debe promoverse" in regdemo.build_description("buena", "1", 0.5)


def test_ensure_mlflow_env_no_toca_aws_si_ya_hay_credenciales(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://x")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "y")
    import boto3

    monkeypatch.setattr(boto3, "client", MagicMock(side_effect=AssertionError("sin AWS")))
    regdemo.ensure_mlflow_env("us-east-1", "stack")
