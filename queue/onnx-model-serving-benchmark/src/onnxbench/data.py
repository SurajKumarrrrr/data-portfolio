"""Deterministic synthetic loan-default dataset.

The data is *synthetic*: it is generated from a hand-written logistic model so the
project runs offline and reproducibly. It is meant to exercise a realistic mix of
numeric and categorical features, not to say anything about real borrowers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES: list[str] = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "months_employed",
    "num_open_accounts",
    "debt_to_income",
]
CATEGORICAL_FEATURES: list[str] = ["employment_type", "region", "purpose"]
FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "default"

CATEGORIES: dict[str, list[str]] = {
    "employment_type": ["salaried", "self_employed", "unemployed", "student"],
    "region": ["north", "south", "east", "west"],
    "purpose": ["car", "home", "education", "business"],
}


def generate_loans(n_rows: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n_rows`` synthetic loan applications with a binary ``default`` label.

    Numeric columns are rounded and stored as float32 so that the native model and the
    ONNX model (which works in float32) see exactly the same input values.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)

    employment = rng.choice(CATEGORIES["employment_type"], n_rows, p=[0.62, 0.2, 0.08, 0.1])
    region = rng.choice(CATEGORIES["region"], n_rows)
    purpose = rng.choice(CATEGORIES["purpose"], n_rows, p=[0.35, 0.3, 0.15, 0.2])

    age = rng.integers(19, 75, n_rows).astype(float)
    base_income = rng.lognormal(mean=10.6, sigma=0.45, size=n_rows)
    income_factor = np.select(
        [employment == "unemployed", employment == "student"], [0.35, 0.45], 1.0
    )
    income = np.round(base_income * income_factor, -1)
    loan_amount = np.round(income * rng.uniform(0.1, 1.2, n_rows), -1)
    credit_score = np.clip(rng.normal(680, 70, n_rows), 300, 850).round()
    months_employed = np.where(
        employment == "unemployed", 0, np.minimum(rng.exponential(60, n_rows), (age - 18) * 12)
    ).round()
    num_open_accounts = rng.poisson(4, n_rows).astype(float)
    debt_to_income = np.clip(rng.beta(2, 5, n_rows) + loan_amount / income * 0.15, 0, 1.5).round(3)

    logit = (
        -2.0
        - 0.012 * (credit_score - 680)
        + 2.2 * (debt_to_income - 0.35)
        + 0.5 * (loan_amount / income)
        - 0.006 * months_employed
        + 0.08 * num_open_accounts
        - 0.01 * (age - 40)
        + np.select(
            [employment == "unemployed", employment == "self_employed", employment == "student"],
            [1.1, 0.35, 0.5],
            0.0,
        )
        + np.where(purpose == "business", 0.45, 0.0)
        + np.where(region == "east", 0.15, 0.0)
        # non-linear interaction that a linear model cannot capture fully
        + 0.9 * ((credit_score < 600) & (debt_to_income > 0.5))
    )
    default = (rng.uniform(size=n_rows) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "months_employed": months_employed,
            "num_open_accounts": num_open_accounts,
            "debt_to_income": debt_to_income,
            "employment_type": employment,
            "region": region,
            "purpose": purpose,
            TARGET: default,
        }
    )
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(np.float32)
    return df
