import numpy as np
import pandas as pd

from pitfs.data_gen import generate


def test_same_seed_is_deterministic():
    a, b = generate(n_customers=200, seed=7), generate(n_customers=200, seed=7)
    pd.testing.assert_frame_equal(a.orders, b.orders)
    pd.testing.assert_frame_equal(a.tickets, b.tickets)


def test_different_seed_differs():
    assert len(generate(n_customers=200, seed=1).orders) != len(generate(n_customers=200, seed=2).orders)


def test_no_events_outside_customer_lifetime():
    data = generate(n_customers=300, seed=3)
    start = pd.Timestamp(data.start)
    merged = data.orders.merge(data.customers, on="customer_id")
    assert (merged["order_ts"] >= merged["signup_date"]).all()
    day = (data.orders["order_ts"] - start).dt.days.to_numpy()
    churn = data.churn_day[data.orders["customer_id"].to_numpy() - 1]
    assert (day < churn).all()
    assert data.orders["order_ts"].max() < pd.Timestamp(data.end_ts)


def test_tickets_spike_before_churn():
    data = generate(n_customers=1000, seed=5)
    start = pd.Timestamp(data.start)
    t = data.tickets.assign(day=(data.tickets["ticket_ts"] - start).dt.days)
    churn = data.churn_day[t["customer_id"].to_numpy() - 1]
    in_window = (t["day"].to_numpy() >= churn - 30) & (churn < data.n_days)
    # the last 30 days before churn are a small share of active days but hold a large share of tickets
    assert in_window.mean() > 0.3
    assert np.isfinite(data.orders["amount"]).all() and (data.orders["amount"] > 0).all()
