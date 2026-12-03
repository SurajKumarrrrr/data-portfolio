"""Polars implementations of the benchmark tasks.

All queries use the lazy API (``scan_parquet`` ... ``collect``) so that Polars can
apply projection/predicate pushdown and fuse operations, which is how Polars is
meant to be used in production pipelines.
"""

from __future__ import annotations

import pandas as pd
import polars as pl

from pdbench.data import DatasetPaths

TOP_K = 3
TOP_N = 100

REVENUE = (pl.col("quantity") * pl.col("unit_price")).alias("revenue")


def _completed(paths: DatasetPaths) -> pl.LazyFrame:
    return pl.scan_parquet(paths.orders).filter(pl.col("status") == "completed")


def read_full(paths: DatasetPaths) -> pl.DataFrame:
    df = pl.read_parquet(paths.orders)
    return pl.DataFrame({"rows": [df.height], "cols": [df.width]})


def filter_groupby(paths: DatasetPaths) -> pl.DataFrame:
    return (
        _completed(paths)
        .with_columns(REVENUE)
        .group_by("country", "channel")
        .agg(
            pl.col("revenue").sum(),
            pl.len().alias("n_orders"),
            pl.col("revenue").mean().alias("avg_order_value"),
        )
        .sort("country", "channel")
        .collect()
    )


def join_aggregate(paths: DatasetPaths) -> pl.DataFrame:
    customers = pl.scan_parquet(paths.customers).select("customer_id", "segment")
    return (
        _completed(paths)
        .join(customers, on="customer_id", how="inner")
        .with_columns(REVENUE)
        .group_by("segment")
        .agg(pl.col("revenue").sum(), pl.col("customer_id").n_unique().alias("n_customers"))
        .with_columns((pl.col("revenue") / pl.col("n_customers")).alias("revenue_per_customer"))
        .sort("segment")
        .collect()
    )


def top_products_per_country(paths: DatasetPaths) -> pl.DataFrame:
    return (
        _completed(paths)
        .with_columns(REVENUE)
        .group_by("country", "product_id")
        .agg(pl.col("revenue").sum())
        .sort(["country", "revenue", "product_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("country").alias("rank"))
        .filter(pl.col("rank") <= TOP_K)
        .select("country", "rank", "product_id", "revenue")
        .collect()
    )


def order_gaps(paths: DatasetPaths) -> pl.DataFrame:
    return (
        _completed(paths)
        .select("order_id", "customer_id", "order_ts", "country")
        .sort("customer_id", "order_ts", "order_id")
        .with_columns(
            (
                (pl.col("order_ts") - pl.col("order_ts").shift(1).over("customer_id"))
                .dt.total_microseconds()
                / 86_400_000_000
            ).alias("gap_days")
        )
        .group_by("country")
        .agg(
            pl.col("gap_days").mean().alias("mean_gap_days"),
            pl.col("gap_days").count().alias("n_gaps"),
        )
        .sort("country")
        .collect()
    )


def daily_rolling(paths: DatasetPaths) -> pl.DataFrame:
    return (
        _completed(paths)
        .with_columns(pl.col("order_ts").dt.truncate("1d").alias("day"), REVENUE)
        .group_by("day")
        .agg(pl.col("revenue").sum())
        .sort("day")
        .with_columns(
            pl.col("revenue").rolling_mean(window_size=7, min_samples=1).alias("revenue_7d_avg")
        )
        .collect()
    )


def top_n_orders(paths: DatasetPaths) -> pl.DataFrame:
    return (
        pl.scan_parquet(paths.orders)
        .select("order_id", "customer_id", REVENUE)
        .sort(["revenue", "order_id"], descending=[True, False])
        .head(TOP_N)
        .collect()
    )


def to_pandas(result: pl.DataFrame) -> pd.DataFrame:
    return result.to_pandas()
