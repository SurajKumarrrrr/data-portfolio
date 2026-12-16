"""Deterministic synthetic loan-application data with scripted drift scenarios.

The data is SYNTHETIC. It mimics a consumer-credit scoring setting: a reference window
(the model's training period) followed by weekly production batches. Drift is injected on
purpose so the monitor has something to find:

* ``income``             gradual shift: +2.5 % per week from week 5 (e.g. wage inflation)
* ``channel``            sudden shift in week 8: a partner campaign makes "partner" 30 % of traffic
* ``channel``            new, unseen category "comparison_portal" from week 11
* ``credit_utilization`` customers become more stretched from week 10
* concept drift          from week 8 partner applicants default more often than before
                         (looser partner screening) - invisible in the inputs alone
* ``age``, ``num_late_payments``, ``employment_type`` stay stable (negative controls)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["age", "income", "credit_utilization", "num_late_payments"]
CATEGORICAL_FEATURES = ["channel", "employment_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "defaulted"

BASE_CHANNELS = {"branch": 0.35, "web": 0.35, "app": 0.25, "partner": 0.05}
EMPLOYMENT = {"employed": 0.70, "self_employed": 0.15, "retired": 0.10, "unemployed": 0.05}


@dataclass(frozen=True)
class Scenario:
    """Knobs for the drift that is injected into production week ``week`` (1-based)."""

    income_drift_start: int = 5
    income_growth_per_week: float = 0.025
    channel_shift_week: int = 8
    partner_share_after_shift: float = 0.30
    new_channel_week: int = 11
    new_channel_share: float = 0.05
    utilization_shift_week: int = 10
    concept_drift_week: int = 8

    @classmethod
    def stable(cls) -> Scenario:
        """No drift at all: every production week comes from the reference distribution."""
        never = 10**9
        return cls(income_drift_start=never, channel_shift_week=never, new_channel_week=never,
                   utilization_shift_week=never, concept_drift_week=never)


def _channel_probs(week: int, sc: Scenario) -> dict[str, float]:
    probs = dict(BASE_CHANNELS)
    if week >= sc.channel_shift_week:
        rest = 1 - sc.partner_share_after_shift
        base_rest = 1 - BASE_CHANNELS["partner"]
        probs = {k: v * rest / base_rest for k, v in BASE_CHANNELS.items() if k != "partner"}
        probs["partner"] = sc.partner_share_after_shift
    if week >= sc.new_channel_week:
        probs = {k: v * (1 - sc.new_channel_share) for k, v in probs.items()}
        probs["comparison_portal"] = sc.new_channel_share
    return probs


def _default_probability(df: pd.DataFrame, partner_effect: float) -> np.ndarray:
    """Ground-truth risk. Utilisation enters non-linearly, which a linear model only approximates."""
    util = df["credit_utilization"].to_numpy()
    logit = (
        -3.1
        - 1.3 * np.log(df["income"].to_numpy() / 45.0)
        + 3.0 * util
        + 6.0 * np.clip(util - 0.6, 0, None)  # risk accelerates above 60 % utilisation
        + 0.7 * df["num_late_payments"].to_numpy()
        - 0.025 * (df["age"].to_numpy() - 40)
    )
    emp = df["employment_type"].map({"unemployed": 0.9, "self_employed": 0.3}).fillna(0.0).to_numpy()
    chan = df["channel"].map({"partner": partner_effect, "comparison_portal": 0.8, "app": 0.1}).fillna(0.0)
    return 1 / (1 + np.exp(-(logit + emp + chan.to_numpy())))


def generate_batch(n: int, week: int, seed: int, scenario: Scenario | None = None) -> pd.DataFrame:
    """One batch of applications. ``week=0`` is the reference (training) window."""
    sc = scenario or Scenario()
    rng = np.random.default_rng([seed, week])

    income_factor = 1.0
    if week >= sc.income_drift_start:
        income_factor = (1 + sc.income_growth_per_week) ** (week - sc.income_drift_start + 1)

    stretched = week >= sc.utilization_shift_week
    util = rng.beta(2.2, 3.0, n) if stretched else rng.beta(2.0, 5.0, n)

    chan_probs = _channel_probs(week, sc)
    df = pd.DataFrame(
        {
            "age": np.clip(rng.normal(40, 11, n), 18, 75).round(),
            "income": (rng.lognormal(np.log(45), 0.4, n) * income_factor).round(2),
            "credit_utilization": util.round(4),
            "num_late_payments": rng.poisson(0.6, n).astype(float),
            "channel": rng.choice(list(chan_probs), size=n, p=list(chan_probs.values())),
            "employment_type": rng.choice(list(EMPLOYMENT), size=n, p=list(EMPLOYMENT.values())),
        }
    )
    # ~1 % missing income, as in real application data
    df.loc[rng.random(n) < 0.01, "income"] = np.nan

    partner_effect = 1.6 if week >= sc.concept_drift_week else 0.6
    risk_df = df.assign(income=df["income"].fillna(45.0))
    df[TARGET] = (rng.random(n) < _default_probability(risk_df, partner_effect)).astype(int)
    df.insert(0, "week", week)
    return df


def generate_dataset(
    n_reference: int = 20_000, n_per_week: int = 3_000, weeks: int = 12, seed: int = 42,
    scenario: Scenario | None = None,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Reference window plus ``weeks`` production batches, fully deterministic for a given seed."""
    reference = generate_batch(n_reference, 0, seed, scenario)
    batches = [generate_batch(n_per_week, w, seed, scenario) for w in range(1, weeks + 1)]
    return reference, batches
