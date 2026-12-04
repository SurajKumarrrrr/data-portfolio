"""Gold layer: business-ready aggregates rebuilt from the current silver snapshot."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
from deltalake import write_deltalake

from lakehouse.config import NON_REVENUE_STATUSES, read_df


def net_revenue(df: pd.DataFrame) -> pd.Series:
    """quantity * unit_price * (1 - discount); 0 for cancelled/returned orders."""
    discount = df["discount_pct"].fillna(0.0) if "discount_pct" in df else 0.0
    gross = df["quantity"] * df["unit_price"] * (1 - discount)
    return gross.where(~df["status"].isin(NON_REVENUE_STATUSES), 0.0).round(2)


def build_daily_revenue(silver: pd.DataFrame) -> pd.DataFrame:
    """Orders and net revenue per order date, country and category."""
    df = silver.assign(
        order_date=pd.to_datetime(silver["order_ts"], utc=True).dt.date,
        net_revenue=net_revenue(silver),
        is_lost=silver["status"].isin(NON_REVENUE_STATUSES),
    )
    out = (
        df.groupby(["order_date", "country", "category"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            lost_orders=("is_lost", "sum"),
            net_revenue=("net_revenue", "sum"),
        )
        .sort_values(["order_date", "country", "category"])
        .reset_index(drop=True)
    )
    out["net_revenue"] = out["net_revenue"].round(2)
    out["lost_orders"] = out["lost_orders"].astype("int64")
    return out


def build_customer_summary(silver: pd.DataFrame) -> pd.DataFrame:
    """Per-customer order count, net revenue and first/last order timestamps."""
    df = silver.assign(net_revenue=net_revenue(silver))
    out = (
        df.groupby("customer_id", as_index=False)
        .agg(
            orders=("order_id", "count"),
            net_revenue=("net_revenue", "sum"),
            first_order_ts=("order_ts", "min"),
            last_order_ts=("order_ts", "max"),
        )
        .sort_values("net_revenue", ascending=False)
        .reset_index(drop=True)
    )
    out["net_revenue"] = out["net_revenue"].round(2)
    return out


def _overwrite(df: pd.DataFrame, path: Path) -> None:
    tbl = pa.Table.from_pandas(df, preserve_index=False)
    write_deltalake(path, tbl, mode="overwrite", schema_mode="overwrite")


def refresh_gold(silver_path: Path, daily_path: Path, customer_path: Path) -> dict[str, int]:
    """Rebuild both gold tables from silver. Returns row counts."""
    silver = read_df(silver_path)
    daily = build_daily_revenue(silver)
    customers = build_customer_summary(silver)
    _overwrite(daily, daily_path)
    _overwrite(customers, customer_path)
    return {"daily_revenue": len(daily), "customer_summary": len(customers)}
