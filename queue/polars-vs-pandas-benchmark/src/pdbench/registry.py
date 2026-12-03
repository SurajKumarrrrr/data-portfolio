"""Task and engine registry: the single place that knows what gets benchmarked."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from pdbench.data import DatasetPaths
from pdbench.engines import duckdb_engine, pandas_engine, polars_engine


@dataclass(frozen=True)
class Task:
    """A benchmark task: what it measures and how to compare engine outputs."""

    name: str
    description: str
    date_columns: tuple[str, ...] = ()


TASKS: tuple[Task, ...] = (
    Task("read_full", "Load the full orders Parquet file into memory"),
    Task("filter_groupby", "Filter completed orders, revenue/count/mean by country x channel"),
    Task("join_aggregate", "Join orders to customers, revenue and distinct customers per segment"),
    Task("top_products_per_country", "Revenue per product, top-3 per country via window rank"),
    Task("order_gaps", "LAG window per customer: mean days between orders by country"),
    Task("daily_rolling", "Daily revenue time series with a 7-day rolling mean",
         date_columns=("day",)),
    Task("top_n_orders", "Top-100 orders by revenue (sort + limit)"),
)

ENGINES: dict[str, ModuleType] = {
    "pandas": pandas_engine,
    "polars": polars_engine,
    "duckdb": duckdb_engine,
}


def get_task(name: str) -> Task:
    for task in TASKS:
        if task.name == name:
            return task
    raise KeyError(f"unknown task: {name}")


def task_function(engine: str, task: str) -> Callable[[DatasetPaths], Any]:
    """Return the callable implementing ``task`` for ``engine``."""
    if engine not in ENGINES:
        raise KeyError(f"unknown engine: {engine}")
    get_task(task)  # validates the name
    return getattr(ENGINES[engine], task)


def to_pandas(engine: str, result: Any):
    return ENGINES[engine].to_pandas(result)
