"""Every engine must return the same answer as pandas for every task."""

import pandas as pd
import pytest

from pdbench.registry import ENGINES, TASKS, get_task, task_function, to_pandas
from pdbench.validate import compare

OTHER_ENGINES = [e for e in ENGINES if e != "pandas"]


@pytest.mark.parametrize("engine", OTHER_ENGINES)
@pytest.mark.parametrize("task", [t.name for t in TASKS])
def test_engine_matches_pandas(small_dataset, engine, task):
    reference = task_function("pandas", task)(small_dataset)
    result = to_pandas(engine, task_function(engine, task)(small_dataset))
    assert compare(reference, result, get_task(task)) is None


def _orders(paths) -> pd.DataFrame:
    return pd.read_parquet(paths.orders)


def test_filter_groupby_totals_match_raw_data(small_dataset):
    raw = _orders(small_dataset)
    completed = raw[raw["status"] == "completed"]
    out = task_function("polars", "filter_groupby")(small_dataset).to_pandas()
    assert out["n_orders"].sum() == len(completed)
    expected = (completed["quantity"] * completed["unit_price"]).sum()
    assert out["revenue"].sum() == pytest.approx(expected)


def test_top_products_has_at_most_three_per_country(small_dataset):
    out = task_function("duckdb", "top_products_per_country")(small_dataset).to_pandas()
    counts = out.groupby("country").size()
    assert (counts <= 3).all()
    assert out.groupby("country")["revenue"].apply(lambda s: s.is_monotonic_decreasing).all()


def test_top_n_orders_returns_100_sorted(small_dataset):
    out = task_function("pandas", "top_n_orders")(small_dataset)
    assert len(out) == 100
    assert out["revenue"].is_monotonic_decreasing


def test_order_gaps_count_equals_orders_minus_customers(small_dataset):
    raw = _orders(small_dataset)
    completed = raw[raw["status"] == "completed"]
    out = task_function("pandas", "order_gaps")(small_dataset)
    # the first order of each customer has no previous order -> no gap
    assert out["n_gaps"].sum() == len(completed) - completed["customer_id"].nunique()


def test_daily_rolling_covers_each_day_once(small_dataset):
    out = task_function("polars", "daily_rolling")(small_dataset).to_pandas()
    assert out["day"].is_unique and out["day"].is_monotonic_increasing
    assert out["revenue_7d_avg"].iloc[0] == pytest.approx(out["revenue"].iloc[0])


def test_read_full_reports_shape(small_dataset):
    for engine in ENGINES:
        out = to_pandas(engine, task_function(engine, "read_full")(small_dataset))
        assert out.iloc[0].tolist() == [5_000, 9]


def test_unknown_names_raise():
    with pytest.raises(KeyError):
        task_function("spark", "filter_groupby")
    with pytest.raises(KeyError):
        task_function("pandas", "nope")
