"""Integracion local: train -> registry -> score-batch -> drift -> promote, con datos
sinteticos y MLflow sqlite en tmp (sin red ni AWS)."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from attrition.batch import run_drift, score_period
from attrition.registry import get_client, load_model_by_alias, promote
from attrition.train import run_training, select_best


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import attrition.config as c

    from .conftest import CONFIG_PATH

    mp = pytest.MonkeyPatch()
    for var in ("MLFLOW_TRACKING_URI", "DATA_BUCKET", "MODEL_ALIAS", "MODEL_NAME"):
        mp.delenv(var, raising=False)
    cfg = c.load_config(CONFIG_PATH)
    tmp = tmp_path_factory.mktemp("e2e")
    from .conftest import build_local_project

    cfg = build_local_project(tmp, cfg)
    cfg.tuning.enabled = False
    summary = run_training(cfg, tune=True)
    yield cfg, summary
    mp.undo()


def test_training_summary(trained):
    cfg, summary = trained
    assert set(summary["models"]) >= {
        "logistic_regression",
        "random_forest",
        "lightgbm",
        "hist_gradient_boosting",
        "lightgbm_optuna",
    }
    assert summary["best_model"] in summary["models"]
    assert summary["registry"]["version"] == "1"
    assert summary["registry"]["promotion"]["promoted"] is True
    assert summary["tuning"]["n_trials"] == 2
    for m in summary["models"].values():
        assert {"test_auc", "test_ks", "test_lift_top10", "test_capture_top20"} <= set(m)


def test_registry_aliases_and_load(trained):
    cfg, _ = trained
    client = get_client(cfg)
    assert (
        str(client.get_model_version_by_alias(cfg.registry.model_name, "champion").version) == "1"
    )
    model, meta = load_model_by_alias(cfg, "challenger")
    assert meta["model_version"] == "1" and hasattr(model, "predict_proba")
    with pytest.raises(LookupError):
        load_model_by_alias(cfg, "no-existe")


def test_score_batch_and_drift(trained):
    cfg, _ = trained
    res = score_period(cfg, cfg.data.train_period)
    df = pd.read_csv(res["outputs"][0])
    assert len(df) == 200 and df["probabilidad_fuga"].is_monotonic_decreasing
    assert {"id_cliente", "decil", "segmento_riesgo", "version_modelo"} <= set(df.columns)
    drift = res["drift"]
    assert drift["n_variables"] > 100 and drift["score_psi"] is not None
    with open(drift["outputs"][0]) as fh:
        assert json.load(fh)["estado_global"] in {"estable", "alerta", "critico"}
    standalone = run_drift(cfg, cfg.data.train_period)
    assert standalone["max_psi"] == pytest.approx(drift["max_psi"])
    skipped = score_period(cfg, cfg.data.train_period, skip_drift=True)
    assert "drift" not in skipped


def test_promote_again_is_noop(trained):
    cfg, _ = trained
    res = promote(cfg)
    assert not res.promoted and res.reason == "el challenger ya es champion"


def test_cli_commands(trained, monkeypatch, tmp_path):
    cfg, _ = trained
    import attrition.cli as cli

    monkeypatch.setattr(cli, "_cfg", lambda: cfg)
    runner = CliRunner()
    r = runner.invoke(cli.app, ["promote"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["challenger_version"] == "1"
    r = runner.invoke(cli.app, ["score-batch", "--period", cfg.data.train_period, "--skip-drift"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli.app, ["publish-features", "--period", "202408"])
    assert r.exit_code == 2
    r = runner.invoke(cli.app, ["upload-raw", "--period", "202408"])
    assert r.exit_code != 0  # sin bucket
    uploaded = []
    monkeypatch.setattr(
        "attrition.io.upload_file", lambda src, uri, region=None: uploaded.append(uri)
    )
    r = runner.invoke(cli.app, ["upload-raw", "--period", "202408", "--bucket", "bkt"])
    assert r.exit_code == 0, r.output
    assert "s3://bkt/raw/202408/train_clientes_sample.csv" in uploaded


def test_cli_train_overrides():
    from attrition.cli import with_train_overrides
    from attrition.config import load_config

    from .conftest import CONFIG_PATH

    base = load_config(CONFIG_PATH, env={})
    out = with_train_overrides(base, "202409", False)
    assert out.data.train_period == "202409" and out.registry.auto_promote is False
    assert base.data.train_period == "202408" and base.registry.auto_promote is True
    assert with_train_overrides(base) == base


def test_cli_train_flags(trained, monkeypatch, tmp_path):
    cfg, _ = trained
    import attrition.cli as cli
    import attrition.train as train_mod

    seen = {}

    def fake_run(c, tune=None, register=True):
        seen.update(period=c.data.train_period, auto=c.registry.auto_promote, tune=tune)
        return {"parent_run_id": "r", "best_model": "m", "selection_reason": "x", "registry": {}}

    monkeypatch.setattr(cli, "_cfg", lambda: cfg)
    monkeypatch.setattr(train_mod, "run_training", fake_run)
    runner = CliRunner()
    args = ["train", "--no-tune", "--period", "202409", "--no-auto-promote"]
    r = runner.invoke(cli.app, [*args, "--summary-path", str(tmp_path / "s.json")])
    assert r.exit_code == 0, r.output
    assert seen == {"period": "202409", "auto": False, "tune": False}
    r = runner.invoke(cli.app, ["train", "--period", "2024-09"])
    assert r.exit_code != 0


def test_simulate_drift(trained, monkeypatch):
    cfg, _ = trained
    from attrition.simulation import run_simulation

    res = run_simulation(cfg, cfg.data.train_period, "combined", intensity=0.8, seed=1)
    assert res["simulacion"] is True and res["estado_global"] in {"alerta", "critico"}
    assert res["max_psi"] > cfg.monitoring.psi_thresholds.alerta
    assert res["score_mean_sim"] != res["score_mean_base"]
    assert all("simulations" in o for o in res["outputs"])
    concept = run_simulation(cfg, cfg.data.train_period, "concept_shift", 0.6, log_mlflow=False)
    assert concept["auc_drop"] > 0 and "reentrenar" in concept
    with pytest.raises(ValueError):
        run_simulation(cfg, cfg.data.train_period, "nope")

    import attrition.cli as cli

    monkeypatch.setattr(cli, "_cfg", lambda: cfg)
    r = CliRunner().invoke(
        cli.app, ["simulate-drift", "-p", cfg.data.train_period, "-s", "all", "--no-mlflow"]
    )
    assert r.exit_code == 0, r.output
    rows = json.loads(r.stdout)["escenarios"]
    assert {row["scenario"] for row in rows} >= {"income_shift", "concept_shift"}
    r = CliRunner().invoke(cli.app, ["simulate-drift", "-p", "202408", "-s", "bad"])
    assert r.exit_code != 0


def test_publish_features_dry_run(trained, monkeypatch):
    cfg, _ = trained
    import attrition.cli as cli

    monkeypatch.setattr(cli, "_cfg", lambda: cfg)
    r = CliRunner().invoke(cli.app, ["publish-features", "-p", cfg.data.train_period, "--dry-run"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    types = {d["FeatureName"]: d["FeatureType"] for d in out["feature_definitions"]}
    assert types["ID_CORRELATIVO"] == "Integral" and types["CODMES"] == "Integral"
    assert types[cfg.feature_store.event_time_feature] == "String"
    assert types["RANG_INGRESO"] == "String" and types["EDAD"] == "Fractional"
    assert out["n_records"] == 200


def test_select_best_rules():
    from types import SimpleNamespace

    a = SimpleNamespace(name="a", metrics={"test_auc": 0.9, "overfit_gap_auc": 0.2})
    b = SimpleNamespace(name="b", metrics={"test_auc": 0.8, "overfit_gap_auc": 0.01})
    assert select_best([a, b], "auc", 0.05)[0].name == "b"
    best, reason = select_best([a], "auc", 0.05)
    assert best.name == "a" and "ninguno" in reason
    with pytest.raises(ValueError):
        select_best([], "auc", 0.05)
