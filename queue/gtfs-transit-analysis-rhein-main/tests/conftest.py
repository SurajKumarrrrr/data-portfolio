from pathlib import Path

import pytest

from gtfs_transit.feed import load_feed

FIXTURE = Path(__file__).parent / "fixtures" / "mini_feed"


@pytest.fixture
def mini_dir() -> Path:
    return FIXTURE


@pytest.fixture
def mini_feed():
    return load_feed(FIXTURE)
