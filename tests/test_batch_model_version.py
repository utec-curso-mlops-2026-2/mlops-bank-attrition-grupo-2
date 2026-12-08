"""El batch (score-batch, drift, simulate-drift, monitor-lotes) usa la MISMA version que la API:
`registry.serving_version` (MODEL_VERSION, desde config/model.json) si esta definida; si no, el
alias. La referencia de drift sale del run de entrenamiento de ESA version. Sin red ni AWS."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from attrition import batch, registry
from attrition.features import build_features, split_feature_types
from attrition.monitoring import build_reference
from tests.conftest import build_local_project


class FakeModel:
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        z = -1.5 - 0.6 * X["FLG_NOMINA"].fillna(0) - 0.2 * X["NRO_ACCES_CANAL3_MENOS0"].fillna(0)
        p = 1 / (1 + np.exp(-z.to_numpy("float64")))
        return np.c_[1 - p, p]


@pytest.fixture
def project(tmp_path, cfg, monkeypatch):
    """Proyecto local + registry falso: v1 = champion (run1), v2 = version fija (run2)."""
    cfg = build_local_project(tmp_path, cfg)
    calls: dict[str, list[Any]] = {"version": [], "alias": [], "reference": []}

    def by_version(c, version):
        calls["version"].append(str(version))
        uri = f"models:/{c.registry.model_name}/{version}"
        meta = {
            "model_name": c.registry.model_name,
            "model_alias": None,
            "model_version": str(version),
            "run_id": f"run{version}",
            "model_uri": uri,
        }
        return FakeModel(), meta

    def by_alias(c, alias=None):
        alias = alias or c.registry.serving_alias
        calls["alias"].append(alias)
        meta = {
            "model_name": c.registry.model_name,
            "model_alias": alias,
            "model_version": "1",
            "run_id": "run1",
            "model_uri": f"models:/{c.registry.model_name}@{alias}",
        }
        return FakeModel(), meta

    from attrition.data import load_raw

    raw = load_raw(cfg, "oot", cfg.data.train_period)
    X = build_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data)
    _, cat = split_feature_types(X, cfg.features)
    reference = build_reference(X, cat, FakeModel().predict_proba(X)[:, 1], 10)

    def fake_reference(run_id):
        calls["reference"].append(run_id)
        return reference

    monkeypatch.setattr(registry, "load_model_by_version", by_version)
    monkeypatch.setattr(registry, "load_model_by_alias", by_alias)
    monkeypatch.setattr(batch, "load_drift_reference", fake_reference)
    return cfg, calls


def _pin(cfg, version):
    cfg.registry.serving_version = version
    return cfg


def _read_drift_summary(cfg, period) -> dict[str, Any]:
    base = batch.output_base(cfg, cfg.scoring.monitoring_prefix)
    path = f"{base}/{period}/drift_summary_{period}.json"
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _mlflow_tags(cfg, run_name: str) -> dict[str, str]:
    import mlflow

    runs = mlflow.search_runs(
        experiment_names=[cfg.mlflow.experiment_name],
        filter_string=f"attributes.run_name = '{run_name}'",
        output_format="list",
    )
    assert runs, run_name
    return runs[0].data.tags


def test_score_batch_uses_pinned_version_and_its_reference(project):
    cfg, calls = project
    cfg = _pin(cfg, "2")
    period = cfg.data.train_period
    result = batch.score_period(cfg, period)

    assert calls["version"] == ["2"] and calls["alias"] == []
    # la referencia de drift es la del run de entrenamiento de v2, no la del champion
    assert calls["reference"] == ["run2"]
    assert result["model"]["model_uri"] == "models:/bank-attrition/2"

    csv = next(u for u in result["outputs"] if u.endswith(".csv"))
    scores = pd.read_csv(csv, dtype={"version_modelo": str})
    assert set(scores["version_modelo"]) == {"2"}
    assert set(scores["run_id"]) == {"run2"}

    summary = _read_drift_summary(cfg, period)
    assert summary["model_version"] == "2"
    assert summary["model_uri"] == "models:/bank-attrition/2"
    assert summary["reference_run_id"] == "run2"

    tags = _mlflow_tags(cfg, f"batch-score-{period}")
    assert tags["model_version"] == "2" and tags["model_uri"] == "models:/bank-attrition/2"
    assert _mlflow_tags(cfg, f"drift-{period}")["model_run_id"] == "run2"


def test_score_batch_falls_back_to_alias(project):
    cfg, calls = project
    cfg = _pin(cfg, None)
    period = cfg.data.train_period
    result = batch.score_period(cfg, period)

    assert calls["version"] == [] and calls["alias"] == ["champion"]
    assert calls["reference"] == ["run1"]
    assert result["model"]["model_version"] == "1"
    assert _read_drift_summary(cfg, period)["model_uri"] == "models:/bank-attrition@champion"


def test_drift_standalone_uses_pinned_version(project):
    cfg, calls = project
    cfg = _pin(cfg, "2")
    summary = batch.run_drift(cfg, cfg.data.train_period)
    assert calls["version"] == ["2"] and calls["alias"] == []
    assert calls["reference"] == ["run2"]
    assert summary["model_version"] == "2"


def test_simulate_drift_uses_pinned_version(project, monkeypatch):
    from attrition import simulation

    cfg, calls = project
    cfg = _pin(cfg, "2")
    result = simulation.run_simulation(
        cfg, cfg.data.train_period, "income_shift", 0.5, 42, log_mlflow=False
    )
    assert calls["version"] == ["2"] and calls["alias"] == []
    assert calls["reference"] == ["run2"]
    assert result["model_version"] == "2"


def test_cloudwatch_adds_model_version_series(cfg, monkeypatch):
    from unittest.mock import MagicMock

    import boto3

    from attrition import monitoring as mon

    fake = MagicMock()
    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    cfg.monitoring.cloudwatch.enabled = True
    summary = {"max_psi": 0.1, "n_critico": 0, "score_psi": None}
    assert mon.publish_cloudwatch(summary, cfg.monitoring, "202411", "m", "us-east-1", "2")
    data = fake.put_metric_data.call_args.kwargs["MetricData"]
    # la serie de la alarma (ModelName, Period) se mantiene; se agrega una con ModelVersion
    dims = [{d["Name"]: d["Value"] for d in m["Dimensions"]} for m in data]
    assert {"ModelName": "m", "Period": "202411"} in dims
    assert {"ModelName": "m", "Period": "202411", "ModelVersion": "2"} in dims
