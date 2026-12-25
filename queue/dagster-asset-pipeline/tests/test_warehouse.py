from datetime import date

import duckdb
import pandas as pd
import pytest

from bikeflow import warehouse
from bikeflow.generate import stations_frame

DAY = date(2026, 6, 1)


@pytest.fixture()
def con():
    c = duckdb.connect(":memory:")
    warehouse.load_stations(c, stations_frame())
    yield c
    c.close()


def _trip(trip_id, start=1, end=2, minutes=10.0, hour=8):
    started = pd.Timestamp(DAY) + pd.Timedelta(hours=hour)
    return {
        "trip_id": trip_id,
        "start_station_id": start,
        "end_station_id": end,
        "started_at": started,
        "ended_at": started + pd.Timedelta(minutes=minutes),
        "bike_id": 1001,
    }


def _frame(rows):
    df = pd.DataFrame(rows)
    df["end_station_id"] = df["end_station_id"].astype("Int64")
    return df


def test_raw_load_is_idempotent(con):
    df = _frame([_trip("a"), _trip("b")])
    assert warehouse.load_raw_trips(con, DAY, df) == 2
    assert warehouse.load_raw_trips(con, DAY, df) == 2
    assert con.execute("SELECT count(*) FROM raw_trips").fetchone()[0] == 2


def test_raw_load_only_replaces_its_own_partition(con):
    warehouse.load_raw_trips(con, DAY, _frame([_trip("a")]))
    warehouse.load_raw_trips(con, date(2026, 6, 2), _frame([_trip("b"), _trip("c")]))
    warehouse.load_raw_trips(con, DAY, _frame([_trip("a")]))
    assert con.execute("SELECT count(*) FROM raw_trips").fetchone()[0] == 3


def test_cleaning_rules_and_reasons(con):
    rows = [
        _trip("ok"),
        _trip("dup"),
        _trip("dup"),
        _trip("no_end", end=None),
        _trip("ghost_station", start=999),
        _trip("negative", minutes=-5),
        _trip("too_long", minutes=600),
    ]
    warehouse.load_raw_trips(con, DAY, _frame(rows))
    stats = warehouse.clean_trips(con, DAY)
    assert stats["clean"] == 2  # "ok" + first "dup"
    assert stats["q_unknown_station"] == 2
    assert stats["q_bad_duration"] == 2
    assert stats["q_duplicate"] == 1
    durations = con.execute("SELECT duration_min FROM clean_trips").fetchall()
    assert all(d == (10.0,) for d in durations)


def test_cleaning_rerun_does_not_duplicate(con):
    warehouse.load_raw_trips(con, DAY, _frame([_trip("a"), _trip("b", end=None)]))
    first = warehouse.clean_trips(con, DAY)
    second = warehouse.clean_trips(con, DAY)
    assert first == second == {"clean": 1, "quarantined": 1, "q_unknown_station": 1}


def test_metrics_zero_fill_and_flow_conservation(con):
    rows = [_trip("t1", 1, 2), _trip("t2", 1, 3), _trip("t3", 3, 1, hour=18)]
    warehouse.load_raw_trips(con, DAY, _frame(rows))
    warehouse.clean_trips(con, DAY)
    n = warehouse.build_daily_station_metrics(con, DAY)
    assert n == len(stations_frame())  # every station gets a row, even with no trips
    m = con.execute(
        "SELECT station_id, departures, arrivals, net_flow, morning_net_flow "
        "FROM daily_station_metrics WHERE station_id IN (1, 2, 3) ORDER BY 1"
    ).fetchall()
    assert m == [(1, 2, 1, -1, -2), (2, 0, 1, 1, 1), (3, 1, 1, 0, 1)]
    total = con.execute("SELECT sum(net_flow) FROM daily_station_metrics").fetchone()[0]
    assert total == 0


def test_rebalancing_report_sign_and_action(con):
    rows = [_trip(f"t{i}", 1, 2) for i in range(5)]
    warehouse.load_raw_trips(con, DAY, _frame(rows))
    warehouse.clean_trips(con, DAY)
    warehouse.build_daily_station_metrics(con, DAY)
    report = warehouse.rebalancing_report(con, top_n=2)
    by_id = report.set_index("station_id")
    assert by_id.loc[1, "avg_net_flow"] == -5.0
    assert by_id.loc[1, "action"] == "deliver bikes"
    assert by_id.loc[2, "action"] == "collect bikes"
