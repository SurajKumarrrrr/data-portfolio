"""Metrics and threshold tuning for imbalanced binary classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class CostModel:
    """Business cost of decisions.

    A missed fraud (false negative) costs the transaction amount (chargeback). Every alert,
    true or false, costs a fixed manual review fee. A false positive additionally carries a
    friction cost for annoying a legitimate customer.
    """

    review_cost: float = 5.0
    false_positive_friction: float = 10.0


DEFAULT_COST = CostModel()


def confusion_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, int]:
    """Confusion-matrix counts when flagging ``scores >= threshold``."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(scores) >= threshold
    return {
        "tp": int(np.sum(pred & y)),
        "fp": int(np.sum(pred & ~y)),
        "fn": int(np.sum(~pred & y)),
        "tn": int(np.sum(~pred & ~y)),
    }


def precision_recall_f1(counts: dict[str, int]) -> tuple[float, float, float]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def expected_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    cost: CostModel = DEFAULT_COST,
) -> float:
    """Total euro cost of flagging ``scores >= threshold``."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(scores) >= threshold
    amounts = np.asarray(amounts, dtype=float)
    missed = amounts[~pred & y].sum()
    reviews = pred.sum() * cost.review_cost
    friction = np.sum(pred & ~y) * cost.false_positive_friction
    return float(missed + reviews + friction)


def candidate_thresholds(scores: np.ndarray, max_candidates: int = 400) -> np.ndarray:
    """Score quantiles (dense in the top 10 %, where alert thresholds live) plus 0.5."""
    levels = np.r_[np.linspace(0.0, 0.9, 50, endpoint=False), np.linspace(0.9, 1.0, max_candidates)]
    qs = np.quantile(scores, levels)
    return np.unique(np.r_[qs, 0.5])


def best_threshold_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    cost: CostModel = DEFAULT_COST,
) -> float:
    """Threshold that minimises total expected cost (to be chosen on validation data)."""
    grid = candidate_thresholds(scores)
    costs = [expected_cost(y_true, scores, amounts, t, cost) for t in grid]
    return float(grid[int(np.argmin(costs))])


def best_threshold_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises F1 on the given data."""
    grid = candidate_thresholds(scores)
    f1s = [precision_recall_f1(confusion_at(y_true, scores, t))[2] for t in grid]
    return float(grid[int(np.argmax(f1s))])


def recall_at_precision(y_true: np.ndarray, scores: np.ndarray, min_precision: float) -> float:
    """Highest recall achievable while keeping precision >= ``min_precision``."""
    y = np.asarray(y_true).astype(bool)
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.cumsum(y[order])
    precision = hits / np.arange(1, len(y) + 1)
    recall = hits / max(y.sum(), 1)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def bootstrap_pr_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for PR-AUC.

    With only ~100-200 positives in a test window, PR-AUC is noisy; the interval shows
    whether differences between strategies are meaningful.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        stats.append(average_precision_score(y[idx], s[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics. PR-AUC is the headline metric for rare positives."""
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "recall_at_p80": recall_at_precision(y_true, scores, 0.80),
    }
