import numpy as np
import pytest

from perflab import datagen


def test_same_seed_is_deterministic(dataset):
    again = datagen.generate(60_000, seed=7)
    assert again.orders.equals(dataset.orders)
    assert again.customers.equals(dataset.customers)
    assert again.products.equals(dataset.products)


def test_different_seed_changes_data(dataset):
    other = datagen.generate(60_000, seed=8)
    assert not other.orders.equals(dataset.orders)


def test_shapes_and_keys(dataset):
    o = dataset.orders.to_pydict()
    assert dataset.orders.num_rows == 60_000
    assert dataset.customers.num_rows == 3_000
    assert dataset.products.num_rows == 200
    assert min(o["customer_id"]) >= 1
    assert max(o["customer_id"]) <= dataset.customers.num_rows
    assert max(o["product_id"]) <= dataset.products.num_rows
    assert len(set(o["order_id"])) == len(o["order_id"])


def test_dates_and_derived_columns_consistent(dataset):
    dates = dataset.orders.column("order_date").to_numpy()
    years = dataset.orders.column("year").to_numpy()
    months = dataset.orders.column("month").to_numpy()
    assert dates.min() >= np.datetime64("2023-01-01")
    assert dates.max() <= np.datetime64("2024-12-31")
    assert (dates.astype("datetime64[Y]").astype(int) + 1970 == years).all()
    assert (dates.astype("datetime64[M]").astype(int) % 12 + 1 == months).all()


def test_rows_arrive_in_random_date_order(dataset):
    dates = dataset.orders.column("order_date").to_numpy()
    assert not (np.diff(dates.astype("int64")) >= 0).all()


def test_amounts_positive_and_skewed_customers(dataset):
    amounts = dataset.orders.column("amount").to_numpy()
    assert (amounts > 0).all()
    ids = dataset.orders.column("customer_id").to_numpy()
    # power-law-ish: the first 10% of customers place far more than 10% of orders
    assert (ids <= 300).mean() > 0.25


def test_invalid_row_count():
    with pytest.raises(ValueError):
        datagen.generate(0)
