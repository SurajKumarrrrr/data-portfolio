"""Deterministic synthetic e-commerce orders with *known, injected* quality issues.

Because we know exactly which problems were planted, we can measure whether the
profiler's alerts find them (recall) without raising alerts elsewhere (precision).
The data is synthetic; it does not describe any real shop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (column, rule) pairs the profiler is expected to flag at warning/error level.
INJECTED_ISSUES: set[tuple[str | None, str]] = {
    (None, "duplicate_rows"),
    ("customer_email", "missing"),
    ("country", "whitespace"),
    ("country", "inconsistent_categories"),
    ("currency", "constant"),
    ("quantity", "unparseable"),
    ("order_date", "datetime_gaps"),
    ("legacy_coupon", "empty_column"),
    ("delivery_days", "missing"),
}

COUNTRIES = ["Germany", "Austria", "Switzerland", "Netherlands", "France", "Poland"]
COUNTRY_P = [0.55, 0.12, 0.10, 0.09, 0.08, 0.06]
CATEGORIES = ["electronics", "books", "fashion", "home", "sports", "toys", "beauty"]
PAYMENT = ["card", "paypal", "invoice", "klarna", "sepa_debit"]


def make_orders(n_rows: int = 50_000, seed: int = 7, inject: bool = True) -> pd.DataFrame:
    """Generate an orders table. With ``inject=False`` the table is clean."""
    rng = np.random.default_rng(seed)
    n_base = int(n_rows * 0.99) if inject else n_rows

    order_ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 366 * 24 * 3600, n_base), unit="s"
    )
    df = pd.DataFrame({
        "order_id": np.arange(100_000, 100_000 + n_base),
        "customer_id": rng.integers(1, n_base // 4, n_base),
        "customer_email": [f"user{i}@example.com" for i in rng.integers(1, 10**6, n_base)],
        "order_date": pd.Series(order_ts).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "country": rng.choice(COUNTRIES, n_base, p=COUNTRY_P),
        "category": rng.choice(CATEGORIES, n_base),
        "payment_method": rng.choice(PAYMENT, n_base, p=[0.35, 0.3, 0.15, 0.12, 0.08]),
        "quantity": rng.integers(1, 6, n_base).astype(str),
        "unit_price_eur": np.round(rng.lognormal(3.2, 0.9, n_base), 2),
        "discount_pct": np.round(rng.choice([0, 5, 10, 15, 20], n_base,
                                            p=[0.6, 0.15, 0.12, 0.08, 0.05]), 1),
        "is_returned": rng.choice(["yes", "no"], n_base, p=[0.11, 0.89]),
        "delivery_days": rng.poisson(3, n_base).astype(float) + 1,
        "currency": "EUR",
        "legacy_coupon": np.nan,
        "review_text": rng.choice(
            ["", "great product", "arrived late", "would buy again", "not as described",
             "fast delivery, good packaging", "ok"], n_base),
    })
    df["review_text"] = df["review_text"].replace("", np.nan)

    if not inject:
        df["currency"] = rng.choice(["EUR", "CHF", "PLN"], n_base, p=[0.84, 0.1, 0.06])
        df["legacy_coupon"] = rng.choice(["NONE", "WELCOME10", "SPRING"], n_base)
        return df

    # 1) ~8% missing emails
    df.loc[rng.random(n_base) < 0.08, "customer_email"] = np.nan
    # 2) messy country labels: casing + trailing whitespace on ~3% of rows
    messy = rng.random(n_base) < 0.03
    df.loc[messy, "country"] = df.loc[messy, "country"].map(
        lambda c: rng.choice([c.lower(), c + " ", c.upper()])
    )
    # 3) non-numeric junk in quantity
    df.loc[rng.random(n_base) < 0.004, "quantity"] = rng.choice(["n/a", "two", "?"])
    # 4) an outage: no orders recorded in August 2024
    month = pd.to_datetime(df["order_date"]).dt.month
    df = df[month != 8].reset_index(drop=True)
    # 5) delivery_days missing for returned orders that were never shipped (~6%)
    df.loc[rng.random(len(df)) < 0.06, "delivery_days"] = np.nan
    # 6) ~1% exact duplicate rows (double-loaded batch)
    dupes = df.sample(n=n_rows - n_base, random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
