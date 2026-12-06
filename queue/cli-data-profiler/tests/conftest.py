from pathlib import Path

import pandas as pd
import pytest

from dataprof.synthetic import make_orders


@pytest.fixture(scope="session")
def messy_orders() -> pd.DataFrame:
    return make_orders(4_000, seed=7, inject=True)


@pytest.fixture(scope="session")
def clean_orders() -> pd.DataFrame:
    return make_orders(4_000, seed=7, inject=False)


@pytest.fixture()
def messy_csv(tmp_path: Path, messy_orders: pd.DataFrame) -> Path:
    path = tmp_path / "orders.csv"
    messy_orders.to_csv(path, index=False)
    return path


@pytest.fixture()
def clean_csv(tmp_path: Path, clean_orders: pd.DataFrame) -> Path:
    path = tmp_path / "orders_clean.csv"
    clean_orders.to_csv(path, index=False)
    return path
