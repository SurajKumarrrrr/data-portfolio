from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from ingest.http_client import ApiClient, RetryPolicy
from ingest.sink import DuckDBSink
from ingest.source_api import FakeOrdersAPI
from ingest.state import StateStore


@pytest.fixture
def api() -> FakeOrdersAPI:
    return FakeOrdersAPI(seed=7, n_initial=300, max_page_size=50)


def make_client(api: FakeOrdersAPI, max_attempts: int = 8) -> ApiClient:
    return ApiClient(
        "http://test",
        transport=httpx.MockTransport(api.handle),
        policy=RetryPolicy(max_attempts=max_attempts),
        sleep=lambda _s: None,
    )


@pytest.fixture
def client(api: FakeOrdersAPI) -> ApiClient:
    c = make_client(api)
    yield c
    c.close()


@pytest.fixture
def sink() -> DuckDBSink:
    s = DuckDBSink(":memory:")
    yield s
    s.close()


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    return StateStore(tmp_path / "state.json")
