import pyarrow.parquet as pq
import pytest

from pdbench.data import COUNTRIES, generate_tables, write_dataset


def test_generation_is_deterministic():
    a_orders, a_customers = generate_tables(1_000, seed=1)
    b_orders, b_customers = generate_tables(1_000, seed=1)
    assert a_orders.equals(b_orders)
    assert a_customers.equals(b_customers)


def test_different_seed_gives_different_data():
    a, _ = generate_tables(1_000, seed=1)
    b, _ = generate_tables(1_000, seed=2)
    assert not a.equals(b)


def test_schema_and_value_ranges():
    orders, customers = generate_tables(2_000, seed=3)
    df = orders.to_pandas()
    assert len(df) == 2_000
    assert df["order_id"].is_unique
    assert df["order_ts"].is_monotonic_increasing
    assert (df["quantity"] >= 1).all()
    assert (df["unit_price"] > 0).all()
    assert set(df["country"]) <= set(COUNTRIES)
    # every order references an existing customer (referential integrity for the join task)
    assert set(df["customer_id"]) <= set(customers.column("customer_id").to_pylist())
    assert customers.num_rows == 100


def test_invalid_size_rejected():
    with pytest.raises(ValueError):
        generate_tables(0)


def test_write_dataset_reuses_existing_files(tmp_path):
    first = write_dataset(500, tmp_path)
    mtime = first.orders.stat().st_mtime_ns
    second = write_dataset(500, tmp_path)
    assert second.orders == first.orders
    assert second.orders.stat().st_mtime_ns == mtime
    assert pq.read_metadata(first.orders).num_rows == 500
