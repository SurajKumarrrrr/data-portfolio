from datetime import date

import duckdb
import pandas as pd
import pytest

from scd2.loader import SCD2Loader

D1, D2, D3, D4 = (date(2026, 3, d) for d in (1, 2, 3, 4))


def snap(*rows: tuple) -> pd.DataFrame:
    """Build a snapshot from (customer_id, name, email, city, segment) tuples."""
    return pd.DataFrame(rows, columns=["customer_id", "name", "email", "city", "segment"])


@pytest.fixture
def con():
    c = duckdb.connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def loader(con):
    return SCD2Loader(con)
