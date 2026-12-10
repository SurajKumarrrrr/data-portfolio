from __future__ import annotations

from datetime import date

import pytest

from datagen.generate import generate

START = date(2026, 11, 16)


@pytest.fixture
def raw_dir(tmp_path):
    """Three small synthetic deliveries in a temp 'raw bucket'."""
    out = tmp_path / "raw"
    generate(out, START, days=3, trips_per_day=300, seed=7)
    return out
