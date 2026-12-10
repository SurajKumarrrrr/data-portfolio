from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from glue_jobs.clean_trips import RAW_COLUMNS, parse_price, to_arrow, transform

RUN_DATE = date(2026, 11, 20)
INGESTED = datetime(2026, 11, 21, 3, 15)


def row(**overrides) -> dict:
    base = {
        "trip_id": "T1",
        "started_at": "2026-11-20 08:00:00",
        "ended_at": "2026-11-20 08:20:00",
        "start_station_id": "FFM-001",
        "end_station_id": "FFM-002",
        "bike_type": "ebike",
        "user_type": "casual",
        "price_eur": "4,00",
    }
    return {**base, **overrides}


def run(*rows):
    return transform(pd.DataFrame(list(rows), columns=RAW_COLUMNS), RUN_DATE, INGESTED)


def test_valid_row_is_typed_and_enriched():
    clean, rejected = run(row())
    assert rejected.empty
    rec = clean.iloc[0]
    assert rec["price_eur"] == pytest.approx(4.0)
    assert rec["duration_min"] == pytest.approx(20.0)
    assert rec["dt"] == "2026-11-20"
    assert rec["started_at"] == pd.Timestamp("2026-11-20 08:00:00")


def test_overnight_trip_lands_in_previous_day_partition():
    clean, _ = run(row(started_at="2026-11-19 23:50:00", ended_at="2026-11-20 00:10:00"))
    assert clean.loc[0, "dt"] == "2026-11-19"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"start_station_id": ""}, "missing_required_field"),
        ({"started_at": "31.02.2026 25:61"}, "unparseable_timestamp"),
        ({"ended_at": "2026-11-20 07:59:00"}, "end_not_after_start"),
        ({"started_at": "2026-11-18 07:00:00"}, "duration_over_24h"),
        ({"started_at": "2026-11-21 08:00:00", "ended_at": "2026-11-21 08:10:00"}, "outside_delivery_window"),
        ({"bike_type": "tandem"}, "unknown_bike_type"),
        ({"user_type": "vip"}, "unknown_user_type"),
        ({"price_eur": "-3,00"}, "invalid_price"),
        ({"price_eur": "abc"}, "invalid_price"),
    ],
)
def test_rules_reject_with_reason(overrides, reason):
    clean, rejected = run(row(**overrides))
    assert clean.empty
    assert rejected["reject_reason"].tolist() == [reason]
    # Rejected rows keep their original raw values for debugging.
    for key, value in overrides.items():
        assert rejected.loc[0, key] == value


def test_first_rule_wins():
    _, rejected = run(row(bike_type="tandem", price_eur="-1"))
    assert rejected.loc[0, "reject_reason"] == "unknown_bike_type"


def test_conflicting_duplicate_rejected_and_exact_duplicate_dropped():
    clean, rejected = run(row(), row(), row(price_eur="99,00"), row(trip_id="T2"))
    assert clean["trip_id"].tolist() == ["T1", "T2"]
    assert clean.loc[0, "price_eur"] == pytest.approx(4.0)
    assert rejected["reject_reason"].tolist() == ["duplicate_trip_id"]


def test_invalid_first_occurrence_does_not_shadow_valid_duplicate():
    clean, rejected = run(row(bike_type="tandem"), row())
    assert clean["trip_id"].tolist() == ["T1"]
    assert rejected["reject_reason"].tolist() == ["unknown_bike_type"]


def test_whitespace_is_trimmed():
    clean, rejected = run(row(bike_type=" ebike ", trip_id=" T9 "))
    assert rejected.empty
    assert clean.loc[0, "trip_id"] == "T9"


def test_missing_column_raises():
    with pytest.raises(ValueError, match="missing columns"):
        transform(pd.DataFrame({"trip_id": ["T1"]}), RUN_DATE, INGESTED)


def test_parse_price_handles_both_decimal_separators():
    parsed = parse_price(pd.Series(["2,50", "3.75", " 1,00 ", "x"], dtype="string"))
    assert parsed.tolist()[:3] == [2.5, 3.75, 1.0]
    assert pd.isna(parsed.iloc[3])


def test_arrow_table_uses_millisecond_timestamps():
    clean, _ = run(row())
    table = to_arrow(clean)
    assert str(table.schema.field("started_at").type) == "timestamp[ms]"
    assert "dt" not in table.column_names  # partition value lives in the path
