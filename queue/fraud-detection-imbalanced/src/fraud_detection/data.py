"""Deterministic synthetic card-transaction generator.

The data is fully synthetic. Legitimate and fraudulent transactions are drawn from
overlapping distributions so that the task is learnable but not trivial, and a share of
frauds deliberately mimics normal behaviour (e.g. account takeover with a known device).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = [
    "grocery",
    "restaurant",
    "fuel",
    "online_retail",
    "electronics",
    "travel",
    "gift_cards",
    "pharmacy",
]
LEGIT_MCC_PROBS = [0.30, 0.18, 0.12, 0.18, 0.06, 0.05, 0.03, 0.08]
FRAUD_MCC_PROBS = [0.06, 0.05, 0.04, 0.30, 0.22, 0.13, 0.17, 0.03]

FEATURE_COLUMNS = [
    "amount",
    "customer_avg_amount_30d",
    "hour",
    "merchant_category",
    "distance_from_home_km",
    "is_foreign",
    "card_present",
    "new_device",
    "txn_count_24h",
    "account_age_days",
]
TARGET = "is_fraud"


@dataclass(frozen=True)
class GeneratorConfig:
    n_transactions: int = 120_000
    fraud_rate: float = 0.008
    n_customers: int = 6_000
    days: int = 120
    mimic_share: float = 0.25
    seed: int = 42


def _hours(rng: np.random.Generator, n: int, night_weight: float) -> np.ndarray:
    """Hour of day as a mixture of a daytime peak and a uniform night component."""
    day = np.clip(rng.normal(14, 3.5, n), 0, 23.99)
    night = rng.uniform(0, 6, n)
    return np.where(rng.random(n) < night_weight, night, day).astype(int)


def _legit_block(rng: np.random.Generator, n: int, cust_avg: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "amount": cust_avg * rng.lognormal(0.0, 0.6, n),
        "hour": _hours(rng, n, night_weight=0.05),
        "merchant_category": rng.choice(MERCHANT_CATEGORIES, n, p=LEGIT_MCC_PROBS),
        "distance_from_home_km": rng.exponential(8, n),
        "is_foreign": (rng.random(n) < 0.03).astype(int),
        "card_present": (rng.random(n) < 0.65).astype(int),
        "new_device": (rng.random(n) < 0.05).astype(int),
        "txn_count_24h": rng.poisson(2.0, n),
    }


def _fraud_block(rng: np.random.Generator, n: int, cust_avg: np.ndarray) -> dict[str, np.ndarray]:
    card_testing = rng.random(n) < 0.3
    big_ticket = cust_avg * rng.lognormal(0.9, 0.7, n)
    tiny = rng.uniform(0.5, 5.0, n)
    far = rng.random(n) < 0.55
    return {
        "amount": np.where(card_testing, tiny, big_ticket),
        "hour": _hours(rng, n, night_weight=0.35),
        "merchant_category": rng.choice(MERCHANT_CATEGORIES, n, p=FRAUD_MCC_PROBS),
        "distance_from_home_km": np.where(far, rng.exponential(250, n), rng.exponential(8, n)),
        "is_foreign": (rng.random(n) < 0.22).astype(int),
        "card_present": (rng.random(n) < 0.25).astype(int),
        "new_device": (rng.random(n) < 0.30).astype(int),
        "txn_count_24h": rng.poisson(3.5, n) + card_testing * rng.poisson(3, n),
    }


def generate_transactions(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a time-ordered transaction table with a binary ``is_fraud`` label."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)

    cust_avg_amount = rng.lognormal(np.log(45), 0.7, cfg.n_customers)
    cust_account_age = rng.integers(30, 3650, cfg.n_customers)

    n_fraud = int(round(cfg.n_transactions * cfg.fraud_rate))
    n_mimic = int(round(n_fraud * cfg.mimic_share))
    n_legit = cfg.n_transactions - n_fraud

    cust_ids = rng.integers(0, cfg.n_customers, cfg.n_transactions)
    avg = cust_avg_amount[cust_ids]
    labels = np.r_[np.zeros(n_legit, int), np.ones(n_fraud, int)]

    legit = _legit_block(rng, n_legit, avg[:n_legit])
    mimic = _legit_block(rng, n_mimic, avg[n_legit : n_legit + n_mimic])
    fraud = _fraud_block(rng, n_fraud - n_mimic, avg[n_legit + n_mimic :])
    cols = {k: np.concatenate([legit[k], mimic[k], fraud[k]]) for k in legit}

    df = pd.DataFrame(cols)
    df.insert(0, "customer_id", cust_ids)
    df["customer_avg_amount_30d"] = avg.round(2)
    df["account_age_days"] = cust_account_age[cust_ids]
    # Takeover-style frauds lean towards younger accounts.
    fraud_idx = labels == 1
    df.loc[fraud_idx, "account_age_days"] = (
        df.loc[fraud_idx, "account_age_days"] * rng.uniform(0.2, 1.0, fraud_idx.sum())
    ).astype(int)
    df["amount"] = df["amount"].clip(0.5, 20_000).round(2)
    df["distance_from_home_km"] = df["distance_from_home_km"].round(1)
    df[TARGET] = labels

    seconds = rng.uniform(0, cfg.days * 86_400, cfg.n_transactions)
    start = pd.Timestamp("2026-01-01")
    df.insert(0, "timestamp", start + pd.to_timedelta(seconds, unit="s"))
    df["timestamp"] = df["timestamp"] + pd.to_timedelta(df["hour"], unit="h") - pd.to_timedelta(
        df["timestamp"].dt.hour, unit="h"
    )
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", np.arange(len(df)))
    return df


def time_split(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train/validation/test split (no shuffling, avoids look-ahead leakage)."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("fractions must be in (0, 1) and sum to < 1")
    ordered = df.sort_values("timestamp", kind="stable")
    n = len(ordered)
    i_train, i_val = int(n * train_frac), int(n * (train_frac + val_frac))
    return ordered.iloc[:i_train], ordered.iloc[i_train:i_val], ordered.iloc[i_val:]
