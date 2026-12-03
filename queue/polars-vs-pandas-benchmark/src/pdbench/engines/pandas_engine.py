"""pandas implementations of the benchmark tasks (idiomatic, vectorised, no apply)."""

from __future__ import annotations

import pandas as pd

from pdbench.data import DatasetPaths

TOP_K = 3
TOP_N = 100


def _completed(paths: DatasetPaths, columns: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(paths.orders, columns=[*columns, "status"])
    df = df[df["status"] == "completed"]
    return df.drop(columns="status")


def read_full(paths: DatasetPaths) -> pd.DataFrame:
    df = pd.read_parquet(paths.orders)
    return pd.DataFrame({"rows": [len(df)], "cols": [df.shape[1]]})


def filter_groupby(paths: DatasetPaths) -> pd.DataFrame:
    df = _completed(paths, ["country", "channel", "quantity", "unit_price"])
    df = df.assign(revenue=df["quantity"] * df["unit_price"])
    out = (
        df.groupby(["country", "channel"], observed=True, sort=True)
        .agg(revenue=("revenue", "sum"), n_orders=("revenue", "size"),
             avg_order_value=("revenue", "mean"))
        .reset_index()
    )
    return out


def join_aggregate(paths: DatasetPaths) -> pd.DataFrame:
    orders = _completed(paths, ["customer_id", "quantity", "unit_price"])
    customers = pd.read_parquet(paths.customers, columns=["customer_id", "segment"])
    df = orders.merge(customers, on="customer_id", how="inner")
    df["revenue"] = df["quantity"] * df["unit_price"]
    out = (
        df.groupby("segment", sort=True)
        .agg(revenue=("revenue", "sum"), n_customers=("customer_id", "nunique"))
        .reset_index()
    )
    out["revenue_per_customer"] = out["revenue"] / out["n_customers"]
    return out


def top_products_per_country(paths: DatasetPaths) -> pd.DataFrame:
    df = _completed(paths, ["country", "product_id", "quantity", "unit_price"])
    df = df.assign(revenue=df["quantity"] * df["unit_price"])
    per_product = df.groupby(["country", "product_id"], as_index=False)["revenue"].sum()
    per_product = per_product.sort_values(
        ["country", "revenue", "product_id"], ascending=[True, False, True]
    )
    per_product["rank"] = per_product.groupby("country").cumcount() + 1
    out = per_product[per_product["rank"] <= TOP_K]
    return out[["country", "rank", "product_id", "revenue"]].reset_index(drop=True)


def order_gaps(paths: DatasetPaths) -> pd.DataFrame:
    df = _completed(paths, ["order_id", "customer_id", "order_ts", "country"])
    df = df.sort_values(["customer_id", "order_ts", "order_id"])
    prev_ts = df.groupby("customer_id")["order_ts"].shift(1)
    df["gap_days"] = (df["order_ts"] - prev_ts).dt.total_seconds() / 86_400
    out = (
        df.groupby("country", sort=True)
        .agg(mean_gap_days=("gap_days", "mean"), n_gaps=("gap_days", "count"))
        .reset_index()
    )
    return out


def daily_rolling(paths: DatasetPaths) -> pd.DataFrame:
    df = _completed(paths, ["order_ts", "quantity", "unit_price"])
    df = df.assign(day=df["order_ts"].dt.floor("D"), revenue=df["quantity"] * df["unit_price"])
    daily = df.groupby("day", sort=True, as_index=False)["revenue"].sum()
    daily["revenue_7d_avg"] = daily["revenue"].rolling(7, min_periods=1).mean()
    return daily


def top_n_orders(paths: DatasetPaths) -> pd.DataFrame:
    df = pd.read_parquet(paths.orders, columns=["order_id", "customer_id", "quantity",
                                                "unit_price"])
    df["revenue"] = df["quantity"] * df["unit_price"]
    # nlargest(keep="all") is a partial sort; the second sort only touches ~TOP_N rows
    # and gives a deterministic order_id tie-break like the SQL/Polars versions.
    candidates = df.nlargest(TOP_N, "revenue", keep="all")
    out = candidates.sort_values(["revenue", "order_id"], ascending=[False, True]).head(TOP_N)
    return out[["order_id", "customer_id", "revenue"]].reset_index(drop=True)


def to_pandas(result: pd.DataFrame) -> pd.DataFrame:
    return result
