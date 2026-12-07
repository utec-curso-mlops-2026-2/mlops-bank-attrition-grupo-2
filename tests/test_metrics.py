import numpy as np
import pytest

from attrition.metrics import (
    auc,
    brier,
    calibration_table,
    capture_and_lift,
    confusion,
    evaluate,
    expected_calibration_error,
    gains_table,
    gini,
    ks_statistic,
    score_distribution_stats,
    segment_table,
    top_mask,
    topk_metrics,
)


def test_perfect_and_inverse_ranking():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert auc(y, s) == 1.0
    assert gini(y, s) == 1.0
    assert ks_statistic(y, s) == pytest.approx(1.0)
    assert gini(y, -s) == -1.0


def test_ks_known_value():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    # tras 0.9: TPR=0.5,FPR=0 ->0.5 ; tras 0.8: 0.5,0.5 ; tras 0.7: 1,0.5 -> 0.5
    assert ks_statistic(y, s) == pytest.approx(0.5)


def test_ks_ties_and_degenerate():
    assert ks_statistic(np.array([1, 0]), np.array([0.5, 0.5])) == 0.0
    assert ks_statistic(np.array([1, 1]), np.array([0.2, 0.3])) == 0.0


def test_capture_and_lift_known():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.linspace(1, 0, 10)
    captured, lift = capture_and_lift(y, s, 20)
    assert captured == 1.0
    assert lift == pytest.approx(5.0)
    assert capture_and_lift(np.zeros(4), s[:4], 50) == (0.0, 0.0)


def test_topk_metrics_and_evaluate():
    # 10 clientes, 2 fugas; contactar el top 20 % = 2 clientes (scores 1.0 y 0.89)
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.linspace(1, 0, 10)
    tm = topk_metrics(y, s, 20)
    assert tm["precision_top20"] == 0.5 and tm["recall_top20"] == 0.5
    assert tm["f1_top20"] == pytest.approx(0.5)
    assert tm["score_cutoff_top20"] == pytest.approx(s[1])
    assert top_mask(s, 20).sum() == 2
    # la matriz usa la misma regla de contacto (no un umbral fijo de probabilidad)
    assert confusion(y, s, 20).tolist() == [[7, 1], [1, 1]]
    ev = evaluate(y, s, 20, [10, 20])
    assert {"auc", "ks", "lift_top10", "capture_top20", "precision_top20", "f1_top20"} <= set(ev)
    assert {"brier", "ece", "mean_score"} <= set(ev)
    assert "precision" not in ev and "f1" not in ev
    assert ev["recall_top20"] == pytest.approx(ev["capture_top20"])
    # sin positivos no divide por cero
    assert topk_metrics(np.zeros(4), s[:4], 50)["recall_top50"] == 0.0


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.6, 20_000)
    y = (rng.random(p.size) < p).astype(int)  # p esta calibrada por construccion
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 1.6, 0, 1)) > 0.1  # sobreestimada
    assert brier(y, p) < brier(y, np.clip(p * 1.6, 0, 1))
    t = calibration_table(y, p, 5)
    assert len(t) == 5 and t["n"].sum() == p.size


def test_segment_table():
    t = segment_table(np.array([1, 0, 0, 1]), np.array(["alto", "alto", "bajo", "bajo"]))
    assert t.set_index("seg").loc["alto", "tasa_real"] == 0.5
    assert t["pct"].sum() == pytest.approx(1.0)


def test_gains_table_and_stats():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    g = gains_table(y, s)
    assert len(g) == 10 and g["captura_acum"].iloc[-1] == pytest.approx(1.0)
    st = score_distribution_stats(s, "x_")
    assert st["x_min"] <= st["x_p50"] <= st["x_max"]
