from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from attrition import monitoring as mon


def test_psi_identical_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    edges = mon.numeric_bin_edges(x, 10)
    e = mon.numeric_proportions(x, edges)
    assert mon.psi_from_proportions(e, e) == pytest.approx(0.0)


def test_psi_shifted_is_high():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(size=5000), rng.normal(loc=1.5, size=5000)
    edges = mon.numeric_bin_edges(ref, 10)
    psi = mon.psi_from_proportions(
        mon.numeric_proportions(ref, edges), mon.numeric_proportions(cur, edges)
    )
    assert psi > 0.25


def test_classify_thresholds(cfg):
    m = cfg.monitoring
    assert mon.classify_psi(0.05, m) == "estable"
    assert mon.classify_psi(0.10, m) == "alerta"
    assert mon.classify_psi(0.25, m) == "alerta"
    assert mon.classify_psi(0.30, m) == "critico"


def test_categorical_unseen_and_nulls():
    p = mon.categorical_proportions(pd.Series(["a", "b", "z", None]), ["a", "b"])
    assert p == [0.25, 0.25, 0.25, 0.25]


def test_empty_numeric_reference():
    assert mon.numeric_bin_edges(pd.Series([np.nan, np.nan]), 10) == [-np.inf, np.inf]


def test_drift_report_and_html(cfg):
    rng = np.random.default_rng(1)
    ref_df = pd.DataFrame({"x": rng.normal(size=2000), "c": rng.choice(["a", "b"], 2000)})
    cur_df = pd.DataFrame({"x": rng.normal(loc=2, size=2000), "c": rng.choice(["a", "b"], 2000)})
    scores_ref, scores_cur = rng.random(2000), rng.random(2000)
    ref = mon.build_reference(ref_df, ["c"], scores_ref, 10)
    table, summary = mon.drift_report(ref, cur_df.drop(columns=[]), scores_cur, cfg.monitoring)
    assert table.iloc[0]["variable"] == "x" and table.iloc[0]["estado"] == "critico"
    assert summary["n_critico"] == 1 and summary["estado_global"] == "critico"
    assert summary["score_estado"] == "estable"
    html = mon.render_html(table, summary, "t")
    assert "<table>" in html and "critico" in html
    # variable ausente en datos actuales se omite
    table2, _ = mon.drift_report(ref, cur_df[["c"]], None, cfg.monitoring)
    assert set(table2["variable"]) == {"c"}


def test_stable_global(cfg):
    df = pd.DataFrame({"x": np.arange(100.0)})
    ref = mon.build_reference(df, [], None, 5)
    _, summary = mon.drift_report(ref, df, None, cfg.monitoring)
    assert summary["estado_global"] == "estable" and summary["score_psi"] is None


def test_cloudwatch_disabled_and_enabled(cfg, monkeypatch):
    summary = {"max_psi": 0.3, "n_critico": 2, "score_psi": 0.01}
    assert mon.publish_cloudwatch(summary, cfg.monitoring, "202408", "m", "us-east-1") is False
    fake = MagicMock()
    import boto3

    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    cfg.monitoring.cloudwatch.enabled = True
    assert mon.publish_cloudwatch(summary, cfg.monitoring, "202408", "m", "us-east-1") is True
    data = fake.put_metric_data.call_args.kwargs["MetricData"]
    assert {d["MetricName"] for d in data} == {"max_psi", "n_variables_criticas", "score_psi"}
