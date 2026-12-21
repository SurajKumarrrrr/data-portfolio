"""Cox proportional-hazards and parametric AFT models on top of lifelines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import (
    CoxPHFitter,
    LogLogisticAFTFitter,
    LogNormalAFTFitter,
    WeibullAFTFitter,
)
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index

from churnsurv.data import TRUE_LOG_HR
from churnsurv.km import kaplan_meier

DURATION, EVENT = "duration_months", "churned"
CATEGORICAL = {
    "plan": ["standard", "premium"],  # reference: basic
    "contract": ["annual"],  # reference: monthly
    "channel": ["paid_ads", "referral"],  # reference: organic
}


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode with fixed reference levels so columns are stable across splits."""
    out = pd.DataFrame(index=df.index)
    for col, levels in CATEGORICAL.items():
        for level in levels:
            out[f"{col}_{level}"] = (df[col] == level).astype(float)
    out["support_tickets_30d"] = df["support_tickets_30d"].astype(float)
    out["age_decades"] = (df["age"] - 40) / 10.0
    return out


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Features + duration + event, the shape lifelines expects."""
    frame = encode_features(df)
    frame[DURATION] = df[DURATION].clip(lower=1e-3)
    frame[EVENT] = df[EVENT]
    return frame


def train_test_split(
    df: pd.DataFrame, test_size: float = 0.25, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    mask = rng.uniform(size=len(df)) < test_size
    return df.loc[~mask].reset_index(drop=True), df.loc[mask].reset_index(drop=True)


def fit_cox(train: pd.DataFrame, penalizer: float = 0.0) -> CoxPHFitter:
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(model_frame(train), duration_col=DURATION, event_col=EVENT)
    return cph


def hazard_ratio_table(cph: CoxPHFitter) -> pd.DataFrame:
    """Estimated HRs with 95% CI next to the generator's true HR."""
    s = cph.summary
    table = pd.DataFrame(
        {
            "hr": s["exp(coef)"],
            "hr_lower_95": s["exp(coef) lower 95%"],
            "hr_upper_95": s["exp(coef) upper 95%"],
            "p_value": s["p"],
        }
    )
    table["true_hr"] = [np.exp(TRUE_LOG_HR[c]) for c in table.index]
    table["true_in_ci"] = (table["true_hr"] >= table["hr_lower_95"]) & (
        table["true_hr"] <= table["hr_upper_95"]
    )
    table.index.name = "covariate"
    return table


def holdout_concordance(cph: CoxPHFitter, test: pd.DataFrame) -> float:
    """Harrell's C on held-out customers (higher risk should churn earlier)."""
    risk = cph.predict_partial_hazard(encode_features(test)).to_numpy()
    return float(concordance_index(test[DURATION], -risk, test[EVENT]))


def ph_assumption(cph: CoxPHFitter, train: pd.DataFrame) -> pd.DataFrame:
    """Schoenfeld-residual test per covariate (rank-transformed time)."""
    res = proportional_hazard_test(cph, model_frame(train), time_transform="rank")
    out = res.summary[["test_statistic", "p"]].copy()
    out.index.name = "covariate"
    return out


def calibration_table(
    cph: CoxPHFitter, test: pd.DataFrame, horizon: float = 12.0, n_bins: int = 5
) -> pd.DataFrame:
    """Predicted vs Kaplan-Meier observed survival at ``horizon`` per risk quintile."""
    x = encode_features(test)
    pred = cph.predict_survival_function(x, times=[horizon]).iloc[0].to_numpy()
    bins = pd.qcut(pred, q=n_bins, labels=False, duplicates="drop")
    rows = []
    for b in sorted(np.unique(bins)):
        m = bins == b
        km = kaplan_meier(test.loc[m, DURATION].to_numpy(), test.loc[m, EVENT].to_numpy())
        rows.append(
            {
                "risk_bin": int(b) + 1,
                "n": int(m.sum()),
                "predicted_survival": float(pred[m].mean()),
                "observed_km_survival": float(km.survival_at(horizon)[0]),
            }
        )
    out = pd.DataFrame(rows)
    out["abs_error"] = (out["predicted_survival"] - out["observed_km_survival"]).abs()
    return out


@dataclass(frozen=True)
class ParametricChoice:
    name: str
    model: object
    aic: dict[str, float]


def fit_best_parametric(train: pd.DataFrame) -> ParametricChoice:
    """Fit Weibull / log-normal / log-logistic AFT models, keep the lowest AIC.

    A parametric tail is needed for lifetime value: Cox leaves the baseline hazard
    undefined beyond the longest observed tenure.
    """
    frame = model_frame(train)
    candidates = {
        "weibull": WeibullAFTFitter(),
        "lognormal": LogNormalAFTFitter(),
        "loglogistic": LogLogisticAFTFitter(),
    }
    aic: dict[str, float] = {}
    for name, fitter in candidates.items():
        fitter.fit(frame, duration_col=DURATION, event_col=EVENT)
        aic[name] = float(fitter.AIC_)
    best = min(aic, key=aic.get)
    return ParametricChoice(name=best, model=candidates[best], aic=aic)
