import numpy as np
import pytest

from attrition.metrics import (
    auc,
    capture_and_lift,
    confusion,
    evaluate,
    gains_table,
    gini,
    ks_statistic,
    score_distribution_stats,
    threshold_metrics,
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


def test_threshold_and_evaluate():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.2, 0.7, 0.4, 0.6])
    tm = threshold_metrics(y, s, 0.5)
    assert tm["precision"] == 0.5 and tm["recall"] == 0.5
    ev = evaluate(y, s, 0.5, [10, 20])
    assert {"auc", "gini", "ks", "lift_top10", "capture_top20", "f1"} <= set(ev)
    assert confusion(y, s, 0.5).tolist() == [[1, 1], [1, 1]]


def test_gains_table_and_stats():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    g = gains_table(y, s)
    assert len(g) == 10 and g["captura_acum"].iloc[-1] == pytest.approx(1.0)
    st = score_distribution_stats(s, "x_")
    assert st["x_min"] <= st["x_p50"] <= st["x_max"]
