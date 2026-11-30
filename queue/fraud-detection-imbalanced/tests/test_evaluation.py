import numpy as np
import pytest

from fraud_detection.evaluation import (
    CostModel,
    best_threshold_cost,
    best_threshold_f1,
    bootstrap_pr_auc_ci,
    confusion_at,
    expected_cost,
    precision_recall_f1,
    ranking_metrics,
    recall_at_precision,
)

Y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
S = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.4, 0.9, 0.35])
AMT = np.array([10, 10, 10, 10, 100, 10, 200, 50], dtype=float)


def test_confusion_counts():
    assert confusion_at(Y, S, 0.5) == {"tp": 2, "fp": 1, "fn": 1, "tn": 4}


def test_precision_recall_f1():
    p, r, f1 = precision_recall_f1({"tp": 2, "fp": 1, "fn": 1, "tn": 4})
    assert p == pytest.approx(2 / 3)
    assert r == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 / 3)


def test_precision_recall_f1_handles_no_predictions():
    assert precision_recall_f1({"tp": 0, "fp": 0, "fn": 3, "tn": 5}) == (0.0, 0.0, 0.0)


def test_expected_cost_by_hand():
    cost = CostModel(review_cost=5, false_positive_friction=10)
    # threshold 0.5 -> flagged: 0.6 (FP), 0.7 (TP), 0.9 (TP); missed: 0.35 (50 EUR)
    assert expected_cost(Y, S, AMT, 0.5, cost) == pytest.approx(50 + 3 * 5 + 1 * 10)


def test_cost_threshold_catches_expensive_fraud():
    # Lowering the threshold to 0.35 catches the 50 EUR fraud at the price of 2 extra FPs.
    t = best_threshold_cost(Y, S, AMT, CostModel(review_cost=1, false_positive_friction=1))
    assert t <= 0.35
    assert confusion_at(Y, S, t)["fn"] == 0


def test_cost_threshold_raises_when_reviews_are_expensive():
    t = best_threshold_cost(Y, S, AMT, CostModel(review_cost=80, false_positive_friction=0))
    assert t > 0.35


def test_best_threshold_f1_is_perfect_when_separable():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = best_threshold_f1(y, s)
    assert precision_recall_f1(confusion_at(y, s, t))[2] == 1.0


def test_recall_at_precision():
    assert recall_at_precision(Y, S, 1.0) == pytest.approx(2 / 3)
    assert recall_at_precision(Y, S, 0.6) == pytest.approx(1.0)
    assert recall_at_precision(Y, S, 0.7) == pytest.approx(2 / 3)  # P=0.67 at k=3 is too low
    assert recall_at_precision(np.array([0, 1]), np.array([0.9, 0.1]), 0.9) == 0.0


def test_ranking_metrics_random_vs_perfect():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.02).astype(int)
    random_scores = rng.random(5000)
    perfect = 0.5 * y + rng.random(5000) * 0.1
    rand_m, perf_m = ranking_metrics(y, random_scores), ranking_metrics(y, perfect)
    assert rand_m["pr_auc"] < 0.06  # close to the base rate
    assert perf_m["pr_auc"] == pytest.approx(1.0)
    assert perf_m["roc_auc"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.05).astype(int)
    s = (y * 0.5 + rng.random(3000)) / 1.5
    lo, hi = bootstrap_pr_auc_ci(y, s, n_boot=200)
    point = ranking_metrics(y, s)["pr_auc"]
    assert lo < point < hi
