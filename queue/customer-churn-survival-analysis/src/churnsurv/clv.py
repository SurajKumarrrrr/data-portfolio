"""Customer lifetime value from survival curves.

Expected discounted margin over the next ``horizon`` months:

    CLV = sum_{m=1..H} margin * fee * P(still subscribed at a+m | subscribed at a) / (1+r)^m

where ``a`` is the customer's current tenure. Conditioning on ``a`` matters: a
customer who already stayed 20 months is past the high-churn early period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churnsurv.models import encode_features


@dataclass(frozen=True)
class CLVConfig:
    horizon_months: int = 36
    annual_discount_rate: float = 0.10
    gross_margin: float = 0.80

    @property
    def monthly_discount(self) -> float:
        return (1 + self.annual_discount_rate) ** (1 / 12) - 1


def discount_factors(cfg: CLVConfig) -> np.ndarray:
    months = np.arange(1, cfg.horizon_months + 1)
    return 1.0 / (1.0 + cfg.monthly_discount) ** months


def clv_from_survival(
    conditional_survival: np.ndarray, monthly_fee: np.ndarray, cfg: CLVConfig
) -> np.ndarray:
    """``conditional_survival`` has shape (n_customers, horizon_months)."""
    cs = np.asarray(conditional_survival, dtype=float)
    if cs.shape[1] != cfg.horizon_months:
        raise ValueError("survival matrix must have one column per horizon month")
    cash = cfg.gross_margin * np.asarray(monthly_fee, dtype=float)[:, None]
    return (cash * cs * discount_factors(cfg)[None, :]).sum(axis=1)


def conditional_survival_matrix(
    model, df: pd.DataFrame, tenure: np.ndarray, horizon_months: int
) -> np.ndarray:
    """S(a+m | x) / S(a | x) for m = 1..H using a fitted lifelines model."""
    x = encode_features(df)
    tenure = np.asarray(tenure, dtype=float)
    months = np.arange(1, horizon_months + 1)
    # lifelines measures ``times`` from ``conditional_after`` and divides by S(a | x).
    surv = model.predict_survival_function(x, times=months, conditional_after=tenure)
    return surv.to_numpy().T


def naive_clv(monthly_fee: np.ndarray, monthly_churn_rate: float, cfg: CLVConfig) -> np.ndarray:
    """Textbook constant-churn CLV (geometric retention) for comparison."""
    retention = (1 - monthly_churn_rate) ** np.arange(1, cfg.horizon_months + 1)
    cs = np.tile(retention, (len(monthly_fee), 1))
    return clv_from_survival(cs, monthly_fee, cfg)


def segment_clv(df: pd.DataFrame, clv: np.ndarray, by: list[str]) -> pd.DataFrame:
    """Mean CLV and customer count per segment, sorted by CLV."""
    tmp = df[by].copy()
    tmp["clv_eur"] = clv
    out = (
        tmp.groupby(by, observed=True)["clv_eur"]
        .agg(customers="size", mean_clv_eur="mean")
        .reset_index()
        .sort_values("mean_clv_eur", ascending=False)
    )
    out["mean_clv_eur"] = out["mean_clv_eur"].round(2)
    return out
