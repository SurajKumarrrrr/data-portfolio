"""Deterministic synthetic e-commerce data (customers, products, orders).

Everything is drawn from a single seeded NumPy generator, so the same ``seed`` and
``n_orders`` always produce byte-identical tables. The orders are emitted in random
date order on purpose: it mimics a fact table built by merging late-arriving extracts
and backfills, which is the worst case for Parquet min/max statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

COUNTRIES = ["DE", "AT", "CH", "FR", "NL", "PL", "IT", "ES"]
COUNTRY_P = [0.46, 0.10, 0.08, 0.10, 0.09, 0.07, 0.05, 0.05]
SEGMENTS = ["consumer", "smb", "enterprise"]
SEGMENT_P = [0.80, 0.17, 0.03]
CATEGORIES = [
    "Electronics", "Home", "Fashion", "Sports", "Books", "Toys",
    "Beauty", "Garden", "Grocery", "Automotive", "Office", "Pets",
]
CHANNELS = ["web", "app", "marketplace"]
CHANNEL_P = [0.55, 0.35, 0.10]
STATUSES = ["completed", "returned", "cancelled"]
STATUS_P = [0.90, 0.06, 0.04]

START_DATE = np.datetime64("2023-01-01")
N_DAYS = 731  # 2023-01-01 .. 2024-12-31


@dataclass(frozen=True)
class Dataset:
    customers: pa.Table
    products: pa.Table
    orders: pa.Table


def _skewed_ids(rng: np.random.Generator, n_ids: int, size: int, power: float) -> np.ndarray:
    """IDs in 1..n_ids where low IDs are much more frequent (heavy customers, best sellers)."""
    u = rng.random(size)
    return (np.floor(n_ids * u**power) + 1).astype(np.int64)


def _day_weights() -> np.ndarray:
    """Business growth over two years plus a weekend bump and a December peak."""
    days = np.arange(N_DAYS)
    dates = START_DATE + days
    weekday = (dates.astype("datetime64[D]").view("int64") - 4) % 7  # 0 = Monday
    month = dates.astype("datetime64[M]").astype(int) % 12 + 1
    w = 1.0 + 0.5 * days / N_DAYS
    w *= np.where(weekday >= 5, 1.25, 1.0)
    w *= np.where(month == 12, 1.6, 1.0)
    return w / w.sum()


def generate(n_orders: int, seed: int = 42) -> Dataset:
    """Generate a star-schema dataset with ``n_orders`` fact rows."""
    if n_orders <= 0:
        raise ValueError("n_orders must be positive")
    rng = np.random.default_rng(seed)
    n_customers = max(1_000, n_orders // 20)
    n_products = max(200, n_orders // 400)

    customers = pa.table(
        {
            "customer_id": np.arange(1, n_customers + 1, dtype=np.int64),
            "country": rng.choice(COUNTRIES, n_customers, p=COUNTRY_P),
            "segment": rng.choice(SEGMENTS, n_customers, p=SEGMENT_P),
            "signup_date": START_DATE
            - np.timedelta64(1500, "D")
            + rng.integers(0, 1500 + N_DAYS, n_customers).astype("timedelta64[D]"),
        }
    )

    cat_p = 1.0 / np.arange(1, len(CATEGORIES) + 1) ** 0.6
    unit_price = np.round(rng.lognormal(mean=3.2, sigma=0.8, size=n_products), 2) + 0.99
    products = pa.table(
        {
            "product_id": np.arange(1, n_products + 1, dtype=np.int64),
            "category": rng.choice(CATEGORIES, n_products, p=cat_p / cat_p.sum()),
            "unit_price": unit_price,
        }
    )

    day_idx = rng.choice(N_DAYS, n_orders, p=_day_weights())
    order_date = START_DATE + day_idx.astype("timedelta64[D]")
    seconds = rng.integers(0, 86_400, n_orders).astype("timedelta64[s]")
    order_ts = order_date.astype("datetime64[s]") + seconds
    customer_id = _skewed_ids(rng, n_customers, n_orders, power=2.0)
    product_id = _skewed_ids(rng, n_products, n_orders, power=2.5)
    quantity = np.minimum(rng.geometric(0.55, n_orders), 10).astype(np.int32)
    discount = rng.choice([0.0, 0.05, 0.10, 0.20], n_orders, p=[0.70, 0.15, 0.10, 0.05])
    amount = np.round(quantity * unit_price[product_id - 1] * (1 - discount), 2)
    years = order_date.astype("datetime64[Y]").astype(int) + 1970
    months = order_date.astype("datetime64[M]").astype(int) % 12 + 1

    orders = pa.table(
        {
            "order_id": np.arange(1, n_orders + 1, dtype=np.int64),
            "order_date": order_date,
            "order_ts": order_ts,
            "year": years.astype(np.int32),
            "month": months.astype(np.int32),
            "customer_id": customer_id,
            "product_id": product_id,
            "channel": rng.choice(CHANNELS, n_orders, p=CHANNEL_P),
            "status": rng.choice(STATUSES, n_orders, p=STATUS_P),
            "quantity": quantity,
            "discount": discount,
            "amount": amount,
        }
    )
    return Dataset(customers=customers, products=products, orders=orders)
