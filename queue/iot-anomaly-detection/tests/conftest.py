import pandas as pd
import pytest

from iot_anomaly.generate import FleetConfig, generate_fleet
from iot_anomaly.pipeline import time_split


@pytest.fixture(scope="session")
def small_cfg() -> FleetConfig:
    return FleetConfig(n_machines=3, days=12, train_days=5, test_events_per_machine=4, seed=7)


@pytest.fixture(scope="session")
def fleet(small_cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_fleet(small_cfg)


@pytest.fixture(scope="session")
def split(fleet, small_cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    return time_split(fleet[0], small_cfg)
