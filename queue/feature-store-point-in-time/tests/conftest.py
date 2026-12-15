from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from pitfs.data_gen import SyntheticData
from pitfs.offline_store import OfflineStore
from pitfs.registry import ALL_VIEWS

START = date(2025, 1, 1)


def ts(day: int, hour: int = 0) -> datetime:
    """Timestamp ``day`` days after START at ``hour``:00."""
    return datetime(2025, 1, 1 + day, hour)


@pytest.fixture
def tiny_data() -> SyntheticData:
    """Two hand-made customers over 10 days, so every feature value can be checked by hand.

    Customer 1: signup day 0, orders on day 0 (10 EUR), day 2 (20 EUR), day 5 (30 EUR), ticket on day 1.
    Customer 2: signup day 3, one order on day 4 (15 EUR).
    """
    customers = pd.DataFrame({"customer_id": [1, 2], "signup_date": pd.to_datetime([ts(0), ts(3)])})
    orders = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "customer_id": [1, 1, 1, 2],
            "order_ts": pd.to_datetime([ts(0, 10), ts(2, 12), ts(5, 18), ts(4, 9)]),
            "amount": [10.0, 20.0, 30.0, 15.0],
        }
    )
    tickets = pd.DataFrame({"ticket_id": [1], "customer_id": [1], "ticket_ts": pd.to_datetime([ts(1, 15)])})
    return SyntheticData(customers, orders, tickets, np.array([10, 10]), START, 10)


@pytest.fixture
def store(tiny_data: SyntheticData):
    s = OfflineStore()
    s.load_sources(tiny_data)
    for v in ALL_VIEWS:
        s.materialize(v)
    yield s
    s.close()
