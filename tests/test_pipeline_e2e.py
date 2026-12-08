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
    assert summary["n_train"] + summary["n_valid"] + summary["n_test"] == summary["n_rows"]
    for m in summary["models"].values():
        # candidatos: solo train/valid. El test es intocable hasta el modelo final.
        assert not any(k.startswith("test_") for k in m)
        assert {"valid_auc", "valid_ks", "valid_capture_top20", "valid_precision_top20"} <= set(m)
        assert m["overfit_gap_valid_auc"] == pytest.approx(
            m["train_auc"] - m["valid_auc"], abs=1e-5
        )
    assert "tuning_improvement_valid_auc" in summary["models"]["lightgbm_optuna"]
    # la seleccion se hace con valid: el elegido es el de mayor valid_auc
    best_valid = max(summary["models"], key=lambda k: summary["models"][k]["valid_auc"])
    assert summary["best_model"] == best_valid
    assert summary["selection_reason"].startswith("max valid_auc")
    final = summary["final"]
    assert final["model"] == summary["best_model"] and final["calibration"] == "sigmoid"
    fm = final["metrics"]
    assert {"test_auc", "test_ks", "test_capture_top20", "test_precision_top20"} <= set(fm)
    assert {"test_brier", "test_ece", "test_brier_raw", "test_ece_raw"} <= set(fm)
    assert any(k.startswith("test_tasa_segmento_") for k in fm)
    assert fm["overfit_gap_auc"] == pytest.approx(fm["train_auc"] - fm["test_auc"], abs=1e-5)


def test_registered_model_is_calibrated(trained):
    cfg, summary = trained
    from sklearn.calibration import CalibratedClassifierCV

    model, meta = load_model_by_alias(cfg, "champion")
    assert isinstance(model, CalibratedClassifierCV)
    assert meta["run_id"] == summary["final"]["run_id"]
    client = get_client(cfg)
    mv = client.get_model_version(cfg.registry.model_name, meta["model_version"])
    assert mv.tags["calibration"] == "sigmoid" and "test_ece" in mv.tags
    # el modelo registrado no usa DICTAMEN, IDs ni fechas
    from attrition.features import expected_feature_names

    names = expected_feature_names(model)
    assert names and summary["n_features"] == len(names)
    assert not [n for n in names if "dictamen" in n.lower() or "procede" in n.lower()]
    assert not {"ID_CORRELATIVO", "CODMES", "ATTRITION"} & set(names)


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

    a = SimpleNamespace(name="a", metrics={"valid_auc": 0.9, "overfit_gap_valid_auc": 0.2})
    b = SimpleNamespace(name="b", metrics={"valid_auc": 0.8, "overfit_gap_valid_auc": 0.01})
    assert select_best([a, b], "auc", 0.05)[0].name == "b"
    best, reason = select_best([a], "auc", 0.05)
    assert best.name == "a" and "ninguno" in reason
    with pytest.raises(ValueError):
        select_best([], "auc", 0.05)


def test_select_best_ignores_test_metrics():
    """Sin sesgo de seleccion: el mejor en test pero peor en valid NO se elige."""
    from types import SimpleNamespace

    best_test = SimpleNamespace(
        name="best_test",
        metrics={"valid_auc": 0.80, "test_auc": 0.95, "overfit_gap_valid_auc": 0.01},
    )
    best_valid = SimpleNamespace(
        name="best_valid",
        metrics={"valid_auc": 0.85, "test_auc": 0.70, "overfit_gap_valid_auc": 0.01},
    )
    best, reason = select_best([best_test, best_valid], "auc", 0.05)
    assert best.name == "best_valid" and "valid_auc" in reason and "test" not in reason


def test_split_train_valid_test(cfg):
    import numpy as np

    from attrition.train import split_data

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.random(1000)}, index=np.arange(1000))
    y = pd.Series((rng.random(1000) < 0.15).astype(int), index=X.index)
    sp = split_data(X, y, cfg)
    assert (len(sp.X_train), len(sp.X_valid), len(sp.X_test)) == (600, 200, 200)
    idx = [set(sp.X_train.index), set(sp.X_valid.index), set(sp.X_test.index)]
    assert not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2])
    for part in (sp.y_train, sp.y_valid, sp.y_test):  # estratificado
        assert part.mean() == pytest.approx(y.mean(), abs=0.01)
    # el test es el mismo que con el split train/test historico (misma semilla y fraccion)
    from sklearn.model_selection import train_test_split

    _, X_te_old = train_test_split(X, test_size=0.2, random_state=cfg.project.seed, stratify=y)
    assert set(X_te_old.index) == idx[2]
