from __future__ import annotations

import hashlib
from datetime import date

import pandas as pd

from datagen.generate import generate, price_for


def _digest(paths) -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def test_generator_is_deterministic(tmp_path):
    a = generate(tmp_path / "a", date(2026, 11, 16), days=2, trips_per_day=200, seed=1)
    b = generate(tmp_path / "b", date(2026, 11, 16), days=2, trips_per_day=200, seed=1)
    c = generate(tmp_path / "c", date(2026, 11, 16), days=2, trips_per_day=200, seed=2)
    assert _digest(a) == _digest(b) != _digest(c)


def test_weekend_volume_lower_and_dirt_injected(tmp_path):
    # 2026-11-20 is a Friday, 2026-11-21 a Saturday.
    fri, sat = generate(tmp_path, date(2026, 11, 20), days=2, trips_per_day=1000, seed=3)
    df_fri = pd.read_csv(fri, dtype=str, keep_default_na=False)
    df_sat = pd.read_csv(sat, dtype=str, keep_default_na=False)
    assert len(df_sat) < len(df_fri)
    assert (df_fri["bike_type"] == "tandem").any() or (df_fri["price_eur"] == "-3,00").any()
    assert df_fri["price_eur"].str.contains(",").all()


def test_tariff():
    assert price_for(10, "classic", "casual") == 1.0
    assert price_for(16, "ebike", "casual") == 4.0
    assert price_for(25, "classic", "member") == 0.0
    assert price_for(46, "classic", "member") == 2.0
