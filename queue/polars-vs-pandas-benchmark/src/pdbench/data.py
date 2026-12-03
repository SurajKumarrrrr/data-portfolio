"""Deterministic synthetic e-commerce dataset used by every benchmark task.

Two tables are written as Parquet so that all three engines start from the same
on-disk bytes:

* ``orders``    - one row per order line (the large fact table)
* ``customers`` - one row per customer (a small dimension table)

The generator uses a fixed NumPy seed, so the same ``n_orders`` always produces
byte-identical data. Nothing here is real customer data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COUNTRIES = np.array(["DE", "AT", "CH", "FR", "NL", "PL", "IT", "ES"])
COUNTRY_WEIGHTS = np.array([0.40, 0.10, 0.08, 0.12, 0.10, 0.08, 0.07, 0.05])
CHANNELS = np.array(["web", "app", "marketplace"])
CHANNEL_WEIGHTS = np.array([0.55, 0.30, 0.15])
STATUSES = np.array(["completed", "returned", "cancelled"])
STATUS_WEIGHTS = np.array([0.86, 0.09, 0.05])
SEGMENTS = np.array(["consumer", "small_business", "enterprise"])
SEGMENT_WEIGHTS = np.array([0.80, 0.17, 0.03])

START_TS = np.datetime64("2025-01-01T00:00:00", "us")
SECONDS_PER_YEAR = 365 * 24 * 3600


@dataclass(frozen=True)
class DatasetPaths:
    """Locations of the generated Parquet files."""

    orders: Path
    customers: Path
    n_orders: int


def generate_tables(n_orders: int, seed: int = 42) -> tuple[pa.Table, pa.Table]:
    """Generate the ``orders`` and ``customers`` tables in memory.

    Customers ~ n_orders / 20 (at least 10), products = 2,000.
    Customer activity is skewed (a few heavy buyers), which makes group-bys and
    joins less uniform than a naive ``randint`` dataset.
    """
    if n_orders <= 0:
        raise ValueError("n_orders must be positive")
    rng = np.random.default_rng(seed)
    n_customers = max(10, n_orders // 20)
    n_products = 2_000

    # Skewed customer activity: draw from a gamma-weighted distribution.
    activity = rng.gamma(shape=0.6, scale=1.0, size=n_customers)
    activity /= activity.sum()
    customer_id = rng.choice(n_customers, size=n_orders, p=activity).astype(np.int64) + 1

    product_prices = np.round(rng.lognormal(mean=3.0, sigma=0.8, size=n_products), 2)
    product_prices = np.clip(product_prices, 0.99, 2_500.0)
    product_id = rng.integers(0, n_products, size=n_orders)
    unit_price = product_prices[product_id]

    offsets = np.sort(rng.integers(0, SECONDS_PER_YEAR, size=n_orders))
    order_ts = START_TS + offsets.astype("timedelta64[s]").astype("timedelta64[us]")

    orders = pa.table(
        {
            "order_id": pa.array(np.arange(1, n_orders + 1, dtype=np.int64)),
            "customer_id": pa.array(customer_id),
            "product_id": pa.array(product_id.astype(np.int64) + 1),
            "order_ts": pa.array(order_ts, type=pa.timestamp("us")),
            "quantity": pa.array((rng.poisson(1.2, size=n_orders) + 1).astype(np.int64)),
            "unit_price": pa.array(unit_price.astype(np.float64)),
            "country": pa.array(rng.choice(COUNTRIES, size=n_orders, p=COUNTRY_WEIGHTS)),
            "channel": pa.array(rng.choice(CHANNELS, size=n_orders, p=CHANNEL_WEIGHTS)),
            "status": pa.array(rng.choice(STATUSES, size=n_orders, p=STATUS_WEIGHTS)),
        }
    )

    signup_offsets = rng.integers(0, 5 * 365, size=n_customers).astype("timedelta64[D]")
    customers = pa.table(
        {
            "customer_id": pa.array(np.arange(1, n_customers + 1, dtype=np.int64)),
            "segment": pa.array(rng.choice(SEGMENTS, size=n_customers, p=SEGMENT_WEIGHTS)),
            "signup_date": pa.array(np.datetime64("2020-01-01") + signup_offsets, type=pa.date32()),
        }
    )
    return orders, customers


def write_dataset(n_orders: int, data_dir: Path, seed: int = 42) -> DatasetPaths:
    """Generate (or reuse) the Parquet files for ``n_orders`` rows."""
    data_dir.mkdir(parents=True, exist_ok=True)
    orders_path = data_dir / f"orders_{n_orders}_s{seed}.parquet"
    customers_path = data_dir / f"customers_{n_orders}_s{seed}.parquet"
    if not (orders_path.exists() and customers_path.exists()):
        orders, customers = generate_tables(n_orders, seed=seed)
        # Moderate row groups so multi-threaded readers can parallelise.
        pq.write_table(orders, orders_path, row_group_size=250_000, compression="snappy")
        pq.write_table(customers, customers_path, compression="snappy")
    return DatasetPaths(orders=orders_path, customers=customers_path, n_orders=n_orders)
