"""Shared fixtures."""

from __future__ import annotations

import os

import pytest


@pytest.fixture
def pg_dsn() -> str:
    dsn = os.environ.get("PG_DSN")
    if not dsn:
        pytest.skip("PG_DSN not set: integration tests need PostgreSQL with wal_level=logical")
    return dsn
