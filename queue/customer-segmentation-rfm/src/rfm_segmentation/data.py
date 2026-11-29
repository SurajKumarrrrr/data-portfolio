"""Deterministic synthetic transaction generator.

Produces an "Online Retail"-style transaction log (invoice lines with quantity,
unit price, country) for a configurable number of customers. Each customer is
drawn from a hidden behavioural persona so that the segmentation can be checked
against a known ground truth. The data is synthetic: it is shaped to look like
an e-commerce log, not to describe any real shop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-07-01")
HISTORY_DAYS = 730
COUNTRIES = ["Germany", "Austria", "Switzerland", "Netherlands", "France"]
COUNTRY_P = [0.62, 0.12, 0.09, 0.09, 0.08]


@dataclass(frozen=True)
class Persona:
    """Behavioural template for a group of customers."""

    name: str
    weight: float
    orders_mean: float  # mean number of orders over the active window
    basket_mean: float  # mean basket value in EUR
    active_start: tuple[int, int]  # first-purchase window, days before snapshot
    last_gap: tuple[int, int]  # days between last purchase and snapshot


PERSONAS: tuple[Persona, ...] = (
    Persona("champion", 0.10, 22, 95, (400, 730), (0, 20)),
    Persona("loyal", 0.18, 9, 60, (300, 730), (5, 60)),
    Persona("new", 0.14, 1.4, 45, (5, 60), (0, 45)),
    Persona("at_risk_high_value", 0.12, 10, 85, (450, 730), (180, 330)),
    Persona("occasional", 0.24, 2.5, 40, (150, 730), (60, 220)),
    Persona("lost", 0.22, 1.2, 30, (420, 730), (330, 700)),
)


def generate_transactions(
    n_customers: int = 4000,
    seed: int = 42,
    dirty_share: float = 0.03,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate invoice lines and the hidden persona per customer.

    Args:
        n_customers: number of customers to simulate.
        seed: RNG seed; the same seed always yields the same data.
        dirty_share: share of extra rows that are cancellations, zero-price
            lines or lines without a customer id (to exercise cleaning).

    Returns:
        ``(transactions, personas)``. ``personas`` maps ``customer_id`` to
        the persona name and is only used for evaluation, never as a feature.
    """
    rng = np.random.default_rng(seed)
    weights = np.array([p.weight for p in PERSONAS])
    persona_idx = rng.choice(len(PERSONAS), size=n_customers, p=weights / weights.sum())

    rows: list[tuple[str, int, pd.Timestamp, int, float, str]] = []
    invoice_counter = 500_000
    persona_rows = []
    for cust_no, p_i in enumerate(persona_idx):
        persona = PERSONAS[p_i]
        customer_id = 10_000 + cust_no
        country = rng.choice(COUNTRIES, p=COUNTRY_P)
        persona_rows.append((customer_id, persona.name))

        last_gap = int(rng.integers(*persona.last_gap))
        first_ago = int(rng.integers(*persona.active_start))
        first_ago = max(first_ago, last_gap)
        n_orders = max(1, int(rng.poisson(persona.orders_mean)))
        # order dates: last order fixed at last_gap, others uniform in window
        other = rng.integers(last_gap, first_ago + 1, size=n_orders - 1)
        days_ago = np.sort(np.concatenate([[last_gap], other]))[::-1]
        customer_scale = rng.lognormal(0.0, 0.35)

        for d in days_ago:
            invoice_counter += 1
            invoice_no = str(invoice_counter)
            date = (
                SNAPSHOT_DATE
                - pd.Timedelta(days=int(d))
                - pd.Timedelta(minutes=int(rng.integers(8 * 60, 21 * 60)))
            )
            basket = persona.basket_mean * customer_scale * rng.lognormal(0.0, 0.4)
            n_lines = int(rng.integers(1, 6))
            line_values = rng.dirichlet(np.ones(n_lines)) * basket
            for value in line_values:
                unit_price = round(float(rng.choice([1.25, 2.95, 4.95, 7.5, 12.95, 19.9])), 2)
                quantity = max(1, int(round(value / unit_price)))
                rows.append((invoice_no, customer_id, date, quantity, unit_price, country))

    tx = pd.DataFrame(
        rows,
        columns=["invoice_no", "customer_id", "invoice_date", "quantity", "unit_price", "country"],
    )
    tx = pd.concat([tx, _dirty_rows(tx, rng, dirty_share)], ignore_index=True)
    tx = tx.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    tx["customer_id"] = tx["customer_id"].astype("Int64")
    personas = pd.DataFrame(persona_rows, columns=["customer_id", "persona"])
    return tx, personas


def _dirty_rows(tx: pd.DataFrame, rng: np.random.Generator, share: float) -> pd.DataFrame:
    """Create cancellations, zero-price lines and anonymous lines."""
    n = int(len(tx) * share)
    if n == 0:
        return tx.iloc[0:0]
    sample = tx.sample(n=n, random_state=int(rng.integers(1_000_000))).copy()
    kind = rng.integers(0, 3, size=n)
    sample.loc[kind == 0, "invoice_no"] = "C" + sample.loc[kind == 0, "invoice_no"]
    sample.loc[kind == 0, "quantity"] = -sample.loc[kind == 0, "quantity"]
    sample.loc[kind == 1, "unit_price"] = 0.0
    sample["customer_id"] = sample["customer_id"].astype("float")
    sample.loc[kind == 2, "customer_id"] = np.nan
    return sample
