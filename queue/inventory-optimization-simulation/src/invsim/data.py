"""Deterministic synthetic SKU catalogue and daily demand history.

All data is synthetic. Four demand patterns are generated on purpose so that the
classification and the policies can be compared on smooth, erratic, intermittent
and lumpy items.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PATTERNS = ("smooth", "erratic", "intermittent", "lumpy")
PATTERN_PROBS = (0.40, 0.20, 0.25, 0.15)

# Monday..Sunday multipliers, normalised to mean 1.
_DOW = np.array([1.05, 1.0, 1.0, 1.05, 1.2, 0.9, 0.8])
DOW_WEIGHTS = _DOW / _DOW.mean()

HOLDING_RATE_PER_YEAR = 0.25
START_DATE = "2024-01-01"  # a Monday


def make_catalog(n_skus: int, seed: int = 42) -> pd.DataFrame:
    """Create SKU master data: demand pattern, cost, ordering cost and lead time."""
    rng = np.random.default_rng(seed)
    patterns = rng.choice(PATTERNS, size=n_skus, p=PATTERN_PROBS)
    lt_mean = rng.integers(3, 15, size=n_skus).astype(float)
    return pd.DataFrame(
        {
            "sku": [f"SKU-{i:03d}" for i in range(n_skus)],
            "pattern": patterns,
            "unit_cost": np.round(rng.lognormal(mean=3.0, sigma=0.8, size=n_skus), 2),
            "order_cost": np.round(rng.uniform(30, 120, size=n_skus), 2),
            "lead_time_mean": lt_mean,
            "lead_time_std": np.round(lt_mean * rng.uniform(0.1, 0.3, size=n_skus), 2),
        }
    )


def _negbin(rng: np.random.Generator, mean: np.ndarray, dispersion: float) -> np.ndarray:
    """Negative binomial draws parameterised by mean and dispersion r (var = m + m^2 / r)."""
    p = dispersion / (dispersion + mean)
    return rng.negative_binomial(dispersion, p)


def simulate_pattern(pattern: str, n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Daily integer demand for one SKU of the given pattern."""
    w = np.resize(DOW_WEIGHTS, n_days)
    if pattern == "smooth":
        return rng.poisson(rng.uniform(15, 60) * w)
    if pattern == "erratic":
        return _negbin(rng, rng.uniform(10, 40) * w, dispersion=1.5)
    if pattern == "intermittent":
        occurs = rng.random(n_days) < rng.uniform(0.15, 0.35) * w
        return occurs * (1 + rng.poisson(rng.uniform(2, 6), size=n_days))
    if pattern == "lumpy":
        occurs = rng.random(n_days) < rng.uniform(0.10, 0.30) * w
        sizes = 1 + _negbin(rng, np.full(n_days, rng.uniform(10, 30)), dispersion=0.8)
        return occurs * sizes
    raise ValueError(f"unknown pattern: {pattern}")


def make_demand(catalog: pd.DataFrame, n_days: int, seed: int = 42) -> pd.DataFrame:
    """Long table (date, sku, demand) with one row per SKU and day."""
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range(START_DATE, periods=n_days, freq="D")
    frames = [
        pd.DataFrame(
            {"date": dates, "sku": row.sku, "demand": simulate_pattern(row.pattern, n_days, rng)}
        )
        for row in catalog.itertuples()
    ]
    out = pd.concat(frames, ignore_index=True)
    out["demand"] = out["demand"].astype(int)
    return out
