import io
import json

import pytest
from fastapi.testclient import TestClient

from attrition.serving import metrics
from attrition.serving.app import ModelService, create_app

from .test_api import META, FakeModel


def test_build_emf_record_single_prediction_follows_spec():
    rec = metrics.build_emf_record([0.81234567], ["alto"], "3", timestamp_ms=1_700_000_000_000)
    aws = rec["_aws"]
    assert aws["Timestamp"] == 1_700_000_000_000
    (directive,) = aws["CloudWatchMetrics"]
    assert directive["Namespace"] == "UTEC/BankAttrition/Online"
    assert directive["Dimensions"] == [["ModelVersion"]]
    names = [m["Name"] for m in directive["Metrics"]]
    assert names == ["HighRisk", "Probability"]
    # cada dimension y metrica declarada debe existir como miembro de primer nivel
    for key in ["ModelVersion", *names]:
        assert key in rec
    assert rec["ModelVersion"] == "3"
    assert rec["HighRisk"] == 1 and rec["Probability"] == 0.812346


def test_build_emf_record_multiple_predictions_uses_arrays():
    rec = metrics.build_emf_record([0.1, 0.5, 0.2], ["bajo", "alto", "medio"], 7)
    assert rec["HighRisk"] == [0, 1, 0]
    assert rec["Probability"] == [0.1, 0.5, 0.2]
    assert rec["ModelVersion"] == "7"


def test_build_emf_record_validates_input():
    with pytest.raises(ValueError):
        metrics.build_emf_record([0.1], ["bajo", "alto"], "1")
    with pytest.raises(ValueError):
        metrics.build_emf_record([], [], "1")
    assert metrics.build_emf_record([0.1], ["bajo"], None)["ModelVersion"] == "unknown"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"AWS_LAMBDA_FUNCTION_NAME": "fn"}, True),
        ({"AWS_LAMBDA_FUNCTION_NAME": "fn", "PREDICTION_METRICS_ENABLED": "false"}, False),
        ({"PREDICTION_METRICS_ENABLED": "true"}, True),
    ],
)
def test_metrics_enabled(env, expected):
    assert metrics.metrics_enabled(env) is expected


def test_emit_writes_one_json_line_when_enabled(monkeypatch):
    monkeypatch.setenv("PREDICTION_METRICS_ENABLED", "true")
    monkeypatch.setenv("PREDICTION_METRICS_NAMESPACE", "Test/NS")
    buf = io.StringIO()
    rec = metrics.emit_prediction_metrics([0.2], ["medio"], "2", {"request_id": "r1"}, stream=buf)
    lines = buf.getvalue().splitlines()
    assert len(lines) == 1 and json.loads(lines[0]) == rec
    assert rec["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "Test/NS"
    assert rec["HighRisk"] == 0 and rec["request_id"] == "r1"


def test_emit_is_noop_when_disabled(monkeypatch):
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.delenv("PREDICTION_METRICS_ENABLED", raising=False)
    buf = io.StringIO()
    assert metrics.emit_prediction_metrics([0.9], ["alto"], "1", stream=buf) is None
    assert buf.getvalue() == ""


def _emf_lines(text):
    return [
        json.loads(line) for line in text.splitlines() if line.startswith('{"') and "_aws" in line
    ]


def test_predict_emits_emf_with_served_model_version(cfg, monkeypatch, capsys):
    monkeypatch.setenv("PREDICTION_METRICS_ENABLED", "true")
    from .conftest import ROOT

    body = json.loads((ROOT / "examples" / "request.json").read_text())
    svc = ModelService(cfg, loader=lambda s: (FakeModel(p=0.8), META))
    client = TestClient(create_app(settings=cfg, service=svc))
    capsys.readouterr()
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.text
    (rec,) = _emf_lines(capsys.readouterr().out)
    assert rec["ModelVersion"] == "7" and rec["HighRisk"] == 1 and rec["Probability"] == 0.8
    assert rec["request_id"] == r.json()["request_id"]


def test_predict_does_not_emit_by_default(cfg, monkeypatch, capsys):
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.delenv("PREDICTION_METRICS_ENABLED", raising=False)
    from .conftest import ROOT

    body = json.loads((ROOT / "examples" / "request.json").read_text())
    svc = ModelService(cfg, loader=lambda s: (FakeModel(p=0.05), META))
    client = TestClient(create_app(settings=cfg, service=svc))
    capsys.readouterr()
    assert client.post("/predict", json=body).status_code == 200
    assert _emf_lines(capsys.readouterr().out) == []
