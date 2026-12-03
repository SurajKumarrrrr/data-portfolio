"""DuckDB implementations of the benchmark tasks (plain SQL over Parquet files).

Each task opens a fresh in-memory connection so no cached state leaks between
repetitions, and materialises the result as an Arrow table (the cheapest way to
fully execute a DuckDB query from Python).
"""

from __future__ import annotations

import duckdb
import pandas as pd
import pyarrow as pa

from pdbench.data import DatasetPaths

TOP_K = 3
TOP_N = 100


def _query(sql: str, paths: DatasetPaths) -> pa.Table:
    con = duckdb.connect()
    try:
        sql = sql.format(orders=f"'{paths.orders.as_posix()}'",
                         customers=f"'{paths.customers.as_posix()}'")
        return con.sql(sql).to_arrow_table()
    finally:
        con.close()


def read_full(paths: DatasetPaths) -> pa.Table:
    con = duckdb.connect()
    try:
        table = con.sql(f"SELECT * FROM '{paths.orders.as_posix()}'").to_arrow_table()
    finally:
        con.close()
    return pa.table({"rows": [table.num_rows], "cols": [table.num_columns]})


def filter_groupby(paths: DatasetPaths) -> pa.Table:
    return _query(
        """
        SELECT country, channel,
               SUM(quantity * unit_price) AS revenue,
               COUNT(*)                   AS n_orders,
               AVG(quantity * unit_price) AS avg_order_value
        FROM {orders}
        WHERE status = 'completed'
        GROUP BY country, channel
        ORDER BY country, channel
        """,
        paths,
    )


def join_aggregate(paths: DatasetPaths) -> pa.Table:
    return _query(
        """
        SELECT c.segment,
               SUM(o.quantity * o.unit_price)  AS revenue,
               COUNT(DISTINCT o.customer_id)   AS n_customers,
               SUM(o.quantity * o.unit_price) / COUNT(DISTINCT o.customer_id)
                                               AS revenue_per_customer
        FROM {orders} o
        JOIN {customers} c USING (customer_id)
        WHERE o.status = 'completed'
        GROUP BY c.segment
        ORDER BY c.segment
        """,
        paths,
    )


def top_products_per_country(paths: DatasetPaths) -> pa.Table:
    return _query(
        f"""
        WITH per_product AS (
            SELECT country, product_id, SUM(quantity * unit_price) AS revenue
            FROM {{orders}}
            WHERE status = 'completed'
            GROUP BY country, product_id
        ), ranked AS (
            SELECT *, ROW_NUMBER() OVER (
                       PARTITION BY country ORDER BY revenue DESC, product_id ASC) AS rank
            FROM per_product
        )
        SELECT country, rank, product_id, revenue
        FROM ranked
        WHERE rank <= {TOP_K}
        ORDER BY country, rank
        """,
        paths,
    )


def order_gaps(paths: DatasetPaths) -> pa.Table:
    return _query(
        """
        WITH gaps AS (
            SELECT country,
                   EPOCH(order_ts - LAG(order_ts) OVER (
                       PARTITION BY customer_id ORDER BY order_ts, order_id)) / 86400.0
                       AS gap_days
            FROM {orders}
            WHERE status = 'completed'
        )
        SELECT country, AVG(gap_days) AS mean_gap_days, COUNT(gap_days) AS n_gaps
        FROM gaps
        GROUP BY country
        ORDER BY country
        """,
        paths,
    )


def daily_rolling(paths: DatasetPaths) -> pa.Table:
    return _query(
        """
        WITH daily AS (
            SELECT DATE_TRUNC('day', order_ts) AS day, SUM(quantity * unit_price) AS revenue
            FROM {orders}
            WHERE status = 'completed'
            GROUP BY 1
        )
        SELECT day, revenue,
               AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)
                   AS revenue_7d_avg
        FROM daily
        ORDER BY day
        """,
        paths,
    )


def top_n_orders(paths: DatasetPaths) -> pa.Table:
    return _query(
        f"""
        SELECT order_id, customer_id, quantity * unit_price AS revenue
        FROM {{orders}}
        ORDER BY revenue DESC, order_id ASC
        LIMIT {TOP_N}
        """,
        paths,
    )


def to_pandas(result: pa.Table) -> pd.DataFrame:
    return result.to_pandas()
