import pandas as pd
import pytest

from lakehouse import gold


def silver_frame():
    return pd.DataFrame({
        "order_id": ["O1", "O2", "O3", "O4"],
        "customer_id": ["C1", "C1", "C2", "C3"],
        "country": ["DE", "DE", "AT", "DE"],
        "category": ["books", "books", "home", "books"],
        "quantity": [2, 1, 1, 3],
        "unit_price": [10.0, 50.0, 100.0, 5.0],
        "status": ["paid", "cancelled", "shipped", "created"],
        "discount_pct": [None, None, 0.25, None],
        "order_ts": pd.to_datetime(["2026-11-01T09:00Z", "2026-11-01T10:00Z",
                                    "2026-11-02T09:00Z", "2026-11-01T11:00Z"], utc=True),
    })


def test_net_revenue_applies_discount_and_excludes_cancelled():
    assert gold.net_revenue(silver_frame()).tolist() == [20.0, 0.0, 75.0, 15.0]


def test_net_revenue_without_discount_column():
    df = silver_frame().drop(columns="discount_pct")
    assert gold.net_revenue(df).tolist() == [20.0, 0.0, 100.0, 15.0]


def test_daily_revenue_aggregates():
    out = gold.build_daily_revenue(silver_frame())
    de_books = out[(out.country == "DE") & (out.category == "books")].iloc[0]
    assert de_books.orders == 3
    assert de_books.lost_orders == 1
    assert de_books.net_revenue == pytest.approx(35.0)
    assert len(out) == 2


def test_customer_summary_sorted_by_revenue():
    out = gold.build_customer_summary(silver_frame())
    assert out.customer_id.tolist() == ["C2", "C1", "C3"]
    assert out.set_index("customer_id").loc["C1", "orders"] == 2
