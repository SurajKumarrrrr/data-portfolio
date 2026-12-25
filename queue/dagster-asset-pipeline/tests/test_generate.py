from datetime import date

import pandas as pd

from bikeflow.generate import (
    HOURLY_PROFILE,
    expected_trip_volume,
    generate_trips,
    haversine_km,
    stations_frame,
)


def test_same_day_same_seed_is_identical():
    a = generate_trips(date(2026, 6, 1))
    b = generate_trips(date(2026, 6, 1))
    pd.testing.assert_frame_equal(a, b)


def test_different_days_differ():
    a = generate_trips(date(2026, 6, 1))
    b = generate_trips(date(2026, 6, 2))
    assert not a["trip_id"].equals(b["trip_id"])


def test_dirty_rows_are_injected():
    df = generate_trips(date(2026, 6, 1))
    assert df["end_station_id"].isna().sum() > 0
    assert (df["ended_at"] <= df["started_at"]).sum() > 0
    assert df["trip_id"].duplicated().sum() > 0


def test_clean_generation_without_dirt():
    df = generate_trips(date(2026, 6, 1), dirty_rate=0)
    assert df["end_station_id"].notna().all()
    assert (df["ended_at"] > df["started_at"]).all()
    assert not df["trip_id"].duplicated().any()


def test_weekend_volume_is_lower():
    assert expected_trip_volume(date(2026, 6, 6)) < expected_trip_volume(date(2026, 6, 5))


def test_helpers():
    assert abs(HOURLY_PROFILE.sum() - 1.0) < 1e-12
    st = stations_frame()
    assert st["station_id"].is_unique and st["station_id"].min() == 1
    # Hauptbahnhof -> Konstablerwache is roughly 1.9 km
    assert 1.5 < haversine_km(50.1070, 8.6630, 50.1146, 8.6870) < 2.2
