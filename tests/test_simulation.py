"""Simulacion de drift (bonus B3): escenarios deterministas y criterio de reentrenamiento."""

import numpy as np
import pandas as pd
import pytest

from attrition.features import build_features
from attrition.monitoring import build_reference, drift_report
from attrition.simulation import (
    DATA_SCENARIOS,
    _downgrade_rank,
    compact,
    performance_decision,
    perturb_labels_concept,
    perturb_raw,
)

from .conftest import make_clientes, make_requerimientos


@pytest.fixture
def raw():
    cli = make_clientes(800, seed=3)
    return cli, make_requerimientos(cli["ID_CORRELATIVO"].to_numpy(), 3)


def test_downgrade_rank():
    assert _downgrade_rank("Rang_ingreso_05", 2) == "Rang_ingreso_03"
    assert _downgrade_rank("Rang_ingreso_01", 2) == "Rang_ingreso_01"
    assert _downgrade_rank("Cero", 1) == "Cero"
    assert _downgrade_rank(None, 1) is None


@pytest.mark.parametrize("scenario", DATA_SCENARIOS)
def test_perturb_raw_is_deterministic_and_pure(cfg, raw, scenario):
    cli, req = raw
    before = cli.copy()
    a = perturb_raw(cli, req, scenario, 0.5, cfg, seed=7)
    b = perturb_raw(cli, req, scenario, 0.5, cfg, seed=7)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
    pd.testing.assert_frame_equal(cli, before)  # no muta la entrada
    assert len(a[0]) == len(cli)
    changed = not a[0].equals(cli) or len(a[1]) != len(req)
    assert changed, f"{scenario} no altero los datos"


def test_perturb_raw_unknown(cfg, raw):
    with pytest.raises(ValueError):
        perturb_raw(*raw, "nope", 0.5, cfg)


def test_simulated_drift_is_detected(cfg, raw):
    """Con intensidad alta, el escenario combinado debe salir de 'estable'; sin perturbar, no."""
    cli, req = raw
    X = build_features(cli, req, cfg.features, cfg.data)
    ref = build_reference(X, cfg.features.static_categorical, None, cfg.monitoring.numeric_bins)
    _, base = drift_report(ref, X, None, cfg.monitoring)
    assert base["estado_global"] == "estable"
    cli2, req2 = perturb_raw(cli, req, "combined", 0.8, cfg, seed=1)
    X2 = build_features(cli2, req2, cfg.features, cfg.data)
    table, sim = drift_report(ref, X2, None, cfg.monitoring)
    assert sim["estado_global"] == "critico"
    assert sim["max_psi"] > cfg.monitoring.psi_thresholds.critico
    assert compact(sim)["top_variable"]


def test_concept_labels_and_decision(cfg):
    rng = np.random.default_rng(0)
    scores = rng.random(2000)
    y = pd.Series((rng.random(2000) < scores * 0.4).astype(int))
    y2 = perturb_labels_concept(y, scores, 0.6, seed=1)
    assert y2.sum() > y.sum() and (y2 >= y).all()
    from attrition.simulation import _metrics

    base, sim = _metrics(y.to_numpy(), scores, cfg), _metrics(y2.to_numpy(), scores, cfg)
    decision = performance_decision(base, sim, cfg)
    assert decision["auc_drop"] > 0 and decision["reentrenar"] is True
    same = performance_decision(base, base, cfg)
    assert same["reentrenar"] is (base["capture_top20"] < 0.5 or base["auc"] < 0.7)
