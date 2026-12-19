from datetime import datetime

import duckdb
import pandas as pd
import pytest

from datavault.model import create_raw_vault

DAY1 = datetime(2026, 1, 5)
DAY2 = datetime(2026, 1, 6)
DAY3 = datetime(2026, 1, 7)


@pytest.fixture()
def con():
    connection = duckdb.connect(":memory:")
    create_raw_vault(connection)
    yield connection
    connection.close()


def crm(*rows: tuple[str, str, str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["customer_id", "full_name", "email", "city", "segment"])


def orders(*rows: tuple) -> pd.DataFrame:
    cols = [
        "order_id",
        "customer_id",
        "product_code",
        "order_ts",
        "status",
        "channel",
        "quantity",
        "unit_price",
    ]
    return pd.DataFrame(rows, columns=cols)


def scalar(con, sql: str, params=None):
    return con.execute(sql, params or []).fetchall()[0][0]
