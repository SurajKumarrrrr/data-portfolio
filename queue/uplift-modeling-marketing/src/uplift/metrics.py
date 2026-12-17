"""Uplift evaluation metrics computed from RCT data (no ground truth needed).

Notation for the top ``k`` customers ranked by predicted uplift:
``Y_t(k), N_t(k)`` = conversions / customers in the treated arm,
``Y_c(k), N_c(k)`` = conversions / customers in the control arm.

* Qini curve: ``Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)`` - incremental conversions
  gained by treating the top ``k`` (control arm rescaled to the treated arm size).
* Qini coefficient: area between the model's Qini curve and the straight line of a
  random ranking, with both axes normalised (x = share targeted, y = Q / N).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate(score: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> None:
    if not (len(score) == len(treatment) == len(y)):
        raise ValueError("score, treatment and y must have the same length")
    if len(score) == 0:
        raise ValueError("inputs must not be empty")


def qini_curve(
    score: np.ndarray, treatment: np.ndarray, y: np.ndarray, n_points: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    """Return (share targeted, incremental conversions / N) at ``n_points`` cut-offs."""
    _validate(score, treatment, y)
    order = np.argsort(-np.asarray(score), kind="stable")
    t = np.asarray(treatment)[order]
    yy = np.asarray(y)[order]
    n = len(t)

    n_t = np.concatenate([[0], np.cumsum(t)])
    n_c = np.concatenate([[0], np.cumsum(1 - t)])
    y_t = np.concatenate([[0], np.cumsum(yy * t)])
    y_c = np.concatenate([[0], np.cumsum(yy * (1 - t))])
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n_c > 0, y_t - y_c * n_t / n_c, 0.0)

    ks = np.linspace(0, n, n_points).round().astype(int)
    return ks / n, q[ks] / n


def qini_coefficient(score: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> float:
    """Area between the Qini curve and the random-targeting diagonal."""
    x, q = qini_curve(score, treatment, y)
    random_line = x * q[-1]
    return float(np.trapezoid(q - random_line, x))


def uplift_at_k(score: np.ndarray, treatment: np.ndarray, y: np.ndarray, k: float) -> float:
    """Observed conversion-rate difference (treated - control) in the top ``k`` share."""
    _validate(score, treatment, y)
    if not 0.0 < k <= 1.0:
        raise ValueError("k must be in (0, 1]")
    n_top = max(1, int(round(len(score) * k)))
    top = np.argsort(-np.asarray(score), kind="stable")[:n_top]
    t, yy = np.asarray(treatment)[top], np.asarray(y)[top]
    if t.sum() == 0 or (1 - t).sum() == 0:
        return float("nan")
    return float(yy[t == 1].mean() - yy[t == 0].mean())


def decile_table(
    score: np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
    true_uplift: np.ndarray | None = None,
    bins: int = 10,
) -> pd.DataFrame:
    """Per-decile treated / control conversion rates and observed uplift.

    Decile 1 holds the customers with the highest predicted uplift.
    """
    _validate(score, treatment, y)
    df = pd.DataFrame({"score": score, "t": treatment, "y": y})
    if true_uplift is not None:
        df["true_uplift"] = true_uplift
    ranks = df["score"].rank(method="first", ascending=False)
    df["decile"] = pd.qcut(ranks, bins, labels=list(range(1, bins + 1))).astype(int)

    rows = []
    for d, g in df.groupby("decile"):
        tr, ct = g[g.t == 1], g[g.t == 0]
        row = {
            "decile": d,
            "n": len(g),
            "mean_pred_uplift": g["score"].mean(),
            "treated_cr": tr["y"].mean(),
            "control_cr": ct["y"].mean(),
            "observed_uplift": tr["y"].mean() - ct["y"].mean(),
        }
        if true_uplift is not None:
            row["true_uplift"] = g["true_uplift"].mean()
        rows.append(row)
    return pd.DataFrame(rows)
