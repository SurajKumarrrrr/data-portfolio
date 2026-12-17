"""Deterministic synthetic coupon-campaign data with a known ground-truth uplift.

The generator mimics a randomised controlled trial (RCT) at an online retailer:
half of the customers receive a 5 EUR coupon, half do not, and we observe whether
each customer places an order in the following 14 days.

Because the data is synthetic we also know each customer's *true* conversion
probability with (``p1``) and without (``p0``) the coupon. Those columns are only
used for evaluation - models never see them.

Four classic uplift segments are built into the response surface:

* **Persuadables** - lapsing, price-sensitive customers: the coupon brings them back.
* **Sure things** - frequent buyers who order anyway: coupon only costs margin.
* **Lost causes** - long-inactive customers who do not react to anything.
* **Sleeping dogs** - customers who opted out of marketing: contact annoys them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES: list[str] = [
    "age",
    "tenure_months",
    "orders_last_90d",
    "avg_basket_eur",
    "days_since_last_order",
    "newsletter_opt_in",
    "app_user",
    "region_north",
    "region_south",
    "region_west",
]
REGIONS = np.array(["north", "east", "south", "west"])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def true_logits(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (baseline logit, treatment logit shift) for each customer."""
    recency = df["days_since_last_order"].to_numpy(dtype=float)
    freq = df["orders_last_90d"].to_numpy(dtype=float)
    basket = df["avg_basket_eur"].to_numpy(dtype=float)
    opt_in = df["newsletter_opt_in"].to_numpy(dtype=float)
    app = df["app_user"].to_numpy(dtype=float)
    tenure = df["tenure_months"].to_numpy(dtype=float)

    base = (
        -2.6
        + 0.35 * np.minimum(freq, 6)
        - 0.012 * recency
        + 0.35 * app
        + 0.004 * np.minimum(tenure, 60)
    )

    # Persuadables: lapsing (30-120 days) and price sensitive (small baskets).
    lapsing = np.exp(-(((recency - 70.0) / 35.0) ** 2))
    price_sensitive = _sigmoid((60.0 - basket) / 12.0)
    shift = 1.8 * lapsing * price_sensitive + 0.25 * lapsing
    # Sure things: heavy buyers barely react.
    shift -= 0.25 * np.clip(freq - 3, 0, None)
    # Sleeping dogs: marketing opt-outs react negatively to being contacted.
    shift -= 0.9 * (1.0 - opt_in) * (recency < 45)
    # Lost causes: very long inactivity damps any effect.
    shift *= np.where(recency > 200, 0.2, 1.0)
    return base, shift


def generate_campaign(n: int = 50_000, seed: int = 42, treat_share: float = 0.5) -> pd.DataFrame:
    """Generate a randomised coupon campaign with ``n`` customers.

    Returns a DataFrame with the feature columns, ``treatment`` (0/1),
    ``converted`` (0/1) and the ground-truth columns ``p0``, ``p1``, ``true_uplift``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < treat_share < 1.0:
        raise ValueError("treat_share must be in (0, 1)")
    rng = np.random.default_rng(seed)

    region = rng.choice(REGIONS, size=n, p=[0.2, 0.15, 0.35, 0.3])
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 76, size=n),
            "tenure_months": rng.gamma(2.0, 14.0, size=n).round().astype(int) + 1,
            "orders_last_90d": rng.poisson(1.6, size=n),
            "avg_basket_eur": rng.lognormal(np.log(55.0), 0.45, size=n).round(2),
            "days_since_last_order": rng.exponential(75.0, size=n).round().astype(int).clip(0, 365),
            "newsletter_opt_in": (rng.random(n) < 0.7).astype(int),
            "app_user": (rng.random(n) < 0.4).astype(int),
            "region_north": (region == "north").astype(int),
            "region_south": (region == "south").astype(int),
            "region_west": (region == "west").astype(int),
        }
    )

    base, shift = true_logits(df)
    p0 = _sigmoid(base)
    p1 = _sigmoid(base + shift)
    treatment = (rng.random(n) < treat_share).astype(int)
    p_obs = np.where(treatment == 1, p1, p0)

    df["treatment"] = treatment
    df["converted"] = (rng.random(n) < p_obs).astype(int)
    df["p0"] = p0
    df["p1"] = p1
    df["true_uplift"] = p1 - p0
    return df


def split_frame(
    df: pd.DataFrame, seed: int = 42, val_share: float = 0.2, test_share: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Random train/validation/test split, stratified by treatment arm."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}
    for _, grp in df.groupby("treatment"):
        idx = rng.permutation(grp.index.to_numpy())
        n_test = int(len(idx) * test_share)
        n_val = int(len(idx) * val_share)
        parts["test"].append(df.loc[idx[:n_test]])
        parts["val"].append(df.loc[idx[n_test : n_test + n_val]])
        parts["train"].append(df.loc[idx[n_test + n_val :]])
    train, val, test = (pd.concat(parts[k]).sort_index() for k in ("train", "val", "test"))
    return train, val, test
