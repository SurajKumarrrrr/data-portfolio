"""Deterministic synthetic subscription data with a *known* churn hazard.

Customers sign up over a 30-month window before an observation cutoff. Their true
churn time is drawn from a Weibull proportional-hazards model, so the log hazard
ratios in ``TRUE_LOG_HR`` are the ground truth a Cox model should recover.
Anyone still subscribed at the cutoff is right-censored, exactly like a real
subscription database snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Ground-truth log hazard ratios used by the generator (reference levels:
#: plan=basic, contract=monthly, channel=organic).
TRUE_LOG_HR: dict[str, float] = {
    "plan_standard": -0.25,
    "plan_premium": -0.45,
    "contract_annual": -0.90,
    "channel_paid_ads": 0.35,
    "channel_referral": -0.30,
    "support_tickets_30d": 0.22,
    "age_decades": -0.10,
}

PLAN_FEE_EUR = {"basic": 9.99, "standard": 17.99, "premium": 29.99}


@dataclass(frozen=True)
class GeneratorConfig:
    n_customers: int = 6000
    seed: int = 42
    window_months: float = 30.0
    weibull_shape: float = 0.8  # < 1: churn hazard falls with tenure (typical for subscriptions)
    weibull_scale_months: float = 16.0  # baseline scale for the reference customer
    cutoff_date: str = "2026-07-01"


def _design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the generator's covariates in the same columns as ``TRUE_LOG_HR``."""
    return pd.DataFrame(
        {
            "plan_standard": (df["plan"] == "standard").astype(float),
            "plan_premium": (df["plan"] == "premium").astype(float),
            "contract_annual": (df["contract"] == "annual").astype(float),
            "channel_paid_ads": (df["channel"] == "paid_ads").astype(float),
            "channel_referral": (df["channel"] == "referral").astype(float),
            "support_tickets_30d": df["support_tickets_30d"].astype(float),
            "age_decades": (df["age"] - 40) / 10.0,
        },
        index=df.index,
    )


def true_linear_predictor(df: pd.DataFrame) -> np.ndarray:
    """Ground-truth log relative hazard for each customer."""
    x = _design_matrix(df)
    beta = np.array([TRUE_LOG_HR[c] for c in x.columns])
    return x.to_numpy() @ beta


def generate_customers(cfg: GeneratorConfig | None = None) -> pd.DataFrame:
    """Return one row per customer with ``duration_months`` and ``churned`` (1 = event)."""
    cfg = cfg or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_customers

    plan = rng.choice(["basic", "standard", "premium"], size=n, p=[0.5, 0.35, 0.15])
    contract = rng.choice(["monthly", "annual"], size=n, p=[0.7, 0.3])
    channel = rng.choice(["organic", "paid_ads", "referral"], size=n, p=[0.45, 0.35, 0.20])
    age = np.clip(rng.normal(38, 11, size=n), 18, 80).round().astype(int)
    support_tickets = rng.poisson(0.8, size=n)
    discount = rng.choice([0.0, 0.1, 0.2], size=n, p=[0.7, 0.2, 0.1])
    fee = np.array([PLAN_FEE_EUR[p] for p in plan]) * (1 - discount)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "plan": plan,
            "contract": contract,
            "channel": channel,
            "age": age,
            "support_tickets_30d": support_tickets,
            "monthly_fee_eur": fee.round(2),
        }
    )

    # Weibull PH: S(t|x) = exp(-(t/scale)^k * exp(lp))  ->  inverse-transform sampling.
    lp = true_linear_predictor(df)
    u = rng.uniform(size=n)
    churn_time = cfg.weibull_scale_months * (-np.log(u) / np.exp(lp)) ** (1 / cfg.weibull_shape)

    # Staggered entry: months between signup and the cutoff (administrative censoring).
    months_observed = rng.uniform(0.5, cfg.window_months, size=n)
    cutoff = pd.Timestamp(cfg.cutoff_date)
    df["signup_date"] = (cutoff - pd.to_timedelta(months_observed * 30.4375, unit="D")).normalize()

    df["churned"] = (churn_time <= months_observed).astype(int)
    df["duration_months"] = np.minimum(churn_time, months_observed).clip(min=0.01).round(3)
    return df
