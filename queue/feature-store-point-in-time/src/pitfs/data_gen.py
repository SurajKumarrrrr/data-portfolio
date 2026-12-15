"""Deterministic synthetic event data for a food-delivery style business.

Every customer signs up, orders at a personal Poisson rate and may churn. In the
30 days before churning, ordering slows down and support tickets pile up, so the
behavioural features carry a real (but noisy) signal. The churn date itself is
hidden ground truth and never written to the source tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

DEFAULT_START = date(2025, 1, 1)


@dataclass(frozen=True)
class SyntheticData:
    customers: pd.DataFrame  # customer_id, signup_date
    orders: pd.DataFrame  # order_id, customer_id, order_ts, amount
    tickets: pd.DataFrame  # ticket_id, customer_id, ticket_ts
    churn_day: np.ndarray  # hidden ground truth (day index, n_days = never churned)
    start: date
    n_days: int

    @property
    def end_ts(self) -> datetime:
        """Timestamp right after the last simulated day."""
        return datetime.combine(self.start, datetime.min.time()) + timedelta(days=self.n_days)


def _events_from_counts(
    counts: np.ndarray, start: date, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a (customers x days) count matrix into (customer_idx, timestamp) arrays."""
    cust_idx, day_idx = np.nonzero(counts)
    reps = counts[cust_idx, day_idx]
    cust = np.repeat(cust_idx, reps)
    day = np.repeat(day_idx, reps)
    seconds = rng.integers(8 * 3600, 23 * 3600, size=cust.size)  # orders between 08:00 and 23:00
    base = np.datetime64(start, "s")
    ts = base + day.astype("timedelta64[D]") + seconds.astype("timedelta64[s]")
    order = np.lexsort((ts, cust))
    return cust[order], ts[order]


def generate(
    n_customers: int = 2000,
    n_days: int = 365,
    start: date = DEFAULT_START,
    seed: int = 42,
) -> SyntheticData:
    """Generate customers, orders and support tickets. Same seed -> identical output."""
    rng = np.random.default_rng(seed)
    signup = rng.integers(0, 180, size=n_customers)
    base_rate = rng.gamma(shape=2.0, scale=0.06, size=n_customers)  # mean ~0.12 orders/day
    lifetime = rng.exponential(scale=220.0, size=n_customers)
    churn_day = np.minimum(signup + 30 + lifetime.astype(int), n_days)

    days = np.arange(n_days)
    active = (days >= signup[:, None]) & (days < churn_day[:, None])
    pre_churn = active & (days >= churn_day[:, None] - 30) & (churn_day[:, None] < n_days)

    order_rate = base_rate[:, None] * active * np.where(pre_churn, 0.35, 1.0)
    ticket_rate = active * np.where(pre_churn, 0.05, 0.006)
    order_counts = rng.poisson(order_rate)
    ticket_counts = rng.poisson(ticket_rate)

    o_cust, o_ts = _events_from_counts(order_counts, start, rng)
    t_cust, t_ts = _events_from_counts(ticket_counts, start, rng)
    amounts = np.round(rng.lognormal(mean=3.3, sigma=0.5, size=o_cust.size), 2)

    ids = np.arange(1, n_customers + 1)
    customers = pd.DataFrame(
        {
            "customer_id": ids,
            "signup_date": pd.to_datetime(start) + pd.to_timedelta(signup, unit="D"),
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": np.arange(1, o_cust.size + 1),
            "customer_id": ids[o_cust],
            "order_ts": pd.to_datetime(o_ts),
            "amount": amounts,
        }
    )
    tickets = pd.DataFrame(
        {
            "ticket_id": np.arange(1, t_cust.size + 1),
            "customer_id": ids[t_cust],
            "ticket_ts": pd.to_datetime(t_ts),
        }
    )
    return SyntheticData(customers, orders, tickets, churn_day, start, n_days)
