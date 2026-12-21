"""Kaplan-Meier estimator and log-rank test implemented from scratch with NumPy.

Implemented by hand (instead of only calling lifelines) to show the mechanics:
risk sets, Greenwood variance and the observed-vs-expected logic of the log-rank
test. The test suite checks both against lifelines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class KaplanMeier:
    """Fitted Kaplan-Meier curve. ``table`` has one row per distinct event time."""

    table: pd.DataFrame

    def survival_at(self, t: float | np.ndarray) -> np.ndarray:
        """Step-function lookup of S(t) (right-continuous)."""
        times = self.table["time"].to_numpy()
        surv = np.concatenate([[1.0], self.table["survival"].to_numpy()])
        idx = np.searchsorted(times, np.atleast_1d(t), side="right")
        return surv[idx]

    @property
    def median(self) -> float:
        """Smallest time with S(t) <= 0.5; ``inf`` if the curve never gets there."""
        below = self.table.loc[self.table["survival"] <= 0.5, "time"]
        return float(below.iloc[0]) if len(below) else float("inf")

    def rmst(self, horizon: float) -> float:
        """Restricted mean survival time: area under S(t) on [0, horizon]."""
        times = self.table["time"].to_numpy()
        surv = self.table["survival"].to_numpy()
        keep = times < horizon
        knots = np.concatenate([[0.0], times[keep], [horizon]])
        levels = np.concatenate([[1.0], surv[keep]])
        return float(np.sum(np.diff(knots) * levels))


def kaplan_meier(durations: np.ndarray, events: np.ndarray, alpha: float = 0.05) -> KaplanMeier:
    """Fit a Kaplan-Meier curve with Greenwood log-log confidence intervals."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    if durations.shape != events.shape:
        raise ValueError("durations and events must have the same shape")
    if len(durations) == 0:
        raise ValueError("cannot fit Kaplan-Meier on empty data")

    event_times = np.unique(durations[events == 1])
    # n_at_risk(t) = #{duration >= t}; d(t) = #{duration == t and event}
    sorted_d = np.sort(durations)
    n_at_risk = len(durations) - np.searchsorted(sorted_d, event_times, side="left")
    sorted_ev = np.sort(durations[events == 1])
    d = np.searchsorted(sorted_ev, event_times, side="right") - np.searchsorted(
        sorted_ev, event_times, side="left"
    )

    survival = np.cumprod(1.0 - d / n_at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        greenwood = np.cumsum(d / (n_at_risk * (n_at_risk - d)))
        # log-log transform keeps the interval inside (0, 1)
        z = stats.norm.ppf(1 - alpha / 2)
        se_loglog = np.sqrt(greenwood) / np.abs(np.log(survival))
        lower = survival ** np.exp(z * se_loglog)
        upper = survival ** np.exp(-z * se_loglog)
    lower = np.where(np.isfinite(lower), lower, 0.0)
    upper = np.where(np.isfinite(upper), upper, 1.0)

    table = pd.DataFrame(
        {
            "time": event_times,
            "n_at_risk": n_at_risk,
            "events": d,
            "survival": survival,
            "ci_lower": lower,
            "ci_upper": upper,
        }
    )
    return KaplanMeier(table=table)


@dataclass(frozen=True)
class LogRankResult:
    statistic: float
    dof: int
    p_value: float
    observed: dict[str, float]
    expected: dict[str, float]


def logrank_test(durations: np.ndarray, events: np.ndarray, groups: np.ndarray) -> LogRankResult:
    """K-group log-rank test (chi-square with K-1 degrees of freedom)."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    groups = np.asarray(groups)
    labels = np.unique(groups)
    k = len(labels)
    if k < 2:
        raise ValueError("log-rank test needs at least two groups")

    times = np.unique(durations[events == 1])
    # at_risk[j, g] and deaths[j, g] for every event time j and group g
    at_risk = np.empty((len(times), k))
    deaths = np.empty((len(times), k))
    for g, label in enumerate(labels):
        dur_g = np.sort(durations[groups == label])
        ev_g = np.sort(durations[(groups == label) & (events == 1)])
        at_risk[:, g] = len(dur_g) - np.searchsorted(dur_g, times, side="left")
        deaths[:, g] = np.searchsorted(ev_g, times, side="right") - np.searchsorted(
            ev_g, times, side="left"
        )

    n = at_risk.sum(axis=1)
    d = deaths.sum(axis=1)
    expected = at_risk * (d / n)[:, None]
    o_minus_e = (deaths - expected).sum(axis=0)

    # Hypergeometric covariance matrix of (O - E)
    factor = np.where(n > 1, d * (n - d) / (n**2 * (n - 1)), 0.0)
    cov = np.zeros((k, k))
    for j in range(len(times)):
        r = at_risk[j]
        cov += factor[j] * (np.diag(r * n[j]) - np.outer(r, r))

    # Drop the last group: the K differences sum to zero, so the full matrix is singular.
    u = o_minus_e[:-1]
    v = cov[:-1, :-1]
    statistic = float(u @ np.linalg.solve(v, u))
    dof = k - 1
    return LogRankResult(
        statistic=statistic,
        dof=dof,
        p_value=float(stats.chi2.sf(statistic, dof)),
        observed={str(lbl): float(o) for lbl, o in zip(labels, deaths.sum(axis=0), strict=True)},
        expected={str(lbl): float(e) for lbl, e in zip(labels, expected.sum(axis=0), strict=True)},
    )
