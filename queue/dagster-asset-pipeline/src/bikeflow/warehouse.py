"""DuckDB warehouse layer: DDL plus idempotent, partition-scoped load and transform steps.

All functions take an open DuckDB connection and a partition date. Each write deletes the
partition's rows first and inserts inside one transaction, so a re-run (backfill, retry) never
duplicates data. The Dagster assets are thin wrappers around these functions, which keeps the
business logic testable without Dagster.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

MIN_MINUTES = 1.0
MAX_MINUTES = 240.0

DDL = """
CREATE TABLE IF NOT EXISTS stations (
    station_id INTEGER PRIMARY KEY, station_name VARCHAR, lat DOUBLE, lon DOUBLE,
    kind VARCHAR, capacity INTEGER
);
CREATE TABLE IF NOT EXISTS raw_trips (
    trip_date DATE, trip_id VARCHAR, start_station_id INTEGER, end_station_id INTEGER,
    started_at TIMESTAMP, ended_at TIMESTAMP, bike_id INTEGER
);
CREATE TABLE IF NOT EXISTS clean_trips (
    trip_date DATE, trip_id VARCHAR, start_station_id INTEGER, end_station_id INTEGER,
    started_at TIMESTAMP, ended_at TIMESTAMP, bike_id INTEGER, duration_min DOUBLE,
    PRIMARY KEY (trip_id)
);
CREATE TABLE IF NOT EXISTS quarantine_trips (
    trip_date DATE, trip_id VARCHAR, start_station_id INTEGER, end_station_id INTEGER,
    started_at TIMESTAMP, ended_at TIMESTAMP, bike_id INTEGER, reason VARCHAR
);
CREATE TABLE IF NOT EXISTS daily_station_metrics (
    metric_date DATE, station_id INTEGER, departures INTEGER, arrivals INTEGER,
    net_flow INTEGER, avg_duration_min DOUBLE, morning_net_flow INTEGER,
    PRIMARY KEY (metric_date, station_id)
);
"""


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(DDL)


def load_stations(con: duckdb.DuckDBPyConnection, stations: pd.DataFrame) -> int:
    """Full refresh of the (small) station dimension."""
    ensure_schema(con)
    con.execute("BEGIN")
    con.execute("DELETE FROM stations")
    con.register("stations_df", stations)
    con.execute(
        "INSERT INTO stations SELECT station_id, station_name, lat, lon, kind, capacity "
        "FROM stations_df"
    )
    con.unregister("stations_df")
    con.execute("COMMIT")
    return con.execute("SELECT count(*) FROM stations").fetchone()[0]


def load_raw_trips(con: duckdb.DuckDBPyConnection, day: date, trips: pd.DataFrame) -> int:
    """Replace one day of raw trips exactly as delivered (dirty rows included)."""
    ensure_schema(con)
    con.execute("BEGIN")
    con.execute("DELETE FROM raw_trips WHERE trip_date = ?", [day])
    con.register("trips_df", trips)
    con.execute(
        "INSERT INTO raw_trips SELECT ?::DATE, trip_id, start_station_id, end_station_id, "
        "started_at, ended_at, bike_id FROM trips_df",
        [day],
    )
    con.unregister("trips_df")
    con.execute("COMMIT")
    return _count(con, "raw_trips", "trip_date", day)


def clean_trips(con: duckdb.DuckDBPyConnection, day: date) -> dict[str, int]:
    """Split one day of raw trips into clean rows and quarantined rows with a reason.

    Rules, evaluated in order (first failing rule is the reason):
      unknown_station  start or end station missing / not in the dimension
      bad_duration     ended_at <= started_at, or duration outside [1, 240] minutes
      duplicate        trip_id already seen earlier in the same delivery
    """
    ensure_schema(con)
    classified = f"""
        WITH numbered AS (
            SELECT r.*,
                   date_diff('second', started_at, ended_at) / 60.0 AS duration_min,
                   row_number() OVER (PARTITION BY trip_id ORDER BY started_at) AS rn
            FROM raw_trips r WHERE trip_date = $day
        )
        SELECT n.*,
            CASE
                WHEN s1.station_id IS NULL OR s2.station_id IS NULL THEN 'unknown_station'
                WHEN duration_min < {MIN_MINUTES} OR duration_min > {MAX_MINUTES}
                    THEN 'bad_duration'
                WHEN rn > 1 THEN 'duplicate'
            END AS reason
        FROM numbered n
        LEFT JOIN stations s1 ON s1.station_id = n.start_station_id
        LEFT JOIN stations s2 ON s2.station_id = n.end_station_id
    """
    cols = "trip_date, trip_id, start_station_id, end_station_id, started_at, ended_at, bike_id"
    con.execute("BEGIN")
    con.execute("DELETE FROM clean_trips WHERE trip_date = $day", {"day": day})
    con.execute("DELETE FROM quarantine_trips WHERE trip_date = $day", {"day": day})
    con.execute(
        f"INSERT INTO clean_trips SELECT {cols}, duration_min FROM ({classified}) "
        "WHERE reason IS NULL",
        {"day": day},
    )
    con.execute(
        f"INSERT INTO quarantine_trips SELECT {cols}, reason FROM ({classified}) "
        "WHERE reason IS NOT NULL",
        {"day": day},
    )
    con.execute("COMMIT")
    reasons = dict(
        con.execute(
            "SELECT reason, count(*) FROM quarantine_trips WHERE trip_date = ? GROUP BY 1",
            [day],
        ).fetchall()
    )
    return {
        "clean": _count(con, "clean_trips", "trip_date", day),
        "quarantined": sum(reasons.values()),
        **{f"q_{k}": v for k, v in reasons.items()},
    }


def build_daily_station_metrics(con: duckdb.DuckDBPyConnection, day: date) -> int:
    """Per-station departures, arrivals and net flow for one day (all stations, zero-filled)."""
    ensure_schema(con)
    con.execute("BEGIN")
    con.execute("DELETE FROM daily_station_metrics WHERE metric_date = $day", {"day": day})
    con.execute(
        """
        INSERT INTO daily_station_metrics
        WITH dep AS (
            SELECT start_station_id AS station_id, count(*) AS departures,
                   avg(duration_min) AS avg_duration_min,
                   count(*) FILTER (WHERE hour(started_at) BETWEEN 6 AND 10) AS morning_dep
            FROM clean_trips WHERE trip_date = $day GROUP BY 1
        ), arr AS (
            SELECT end_station_id AS station_id, count(*) AS arrivals,
                   count(*) FILTER (WHERE hour(started_at) BETWEEN 6 AND 10) AS morning_arr
            FROM clean_trips WHERE trip_date = $day GROUP BY 1
        )
        SELECT $day::DATE, s.station_id,
               coalesce(dep.departures, 0), coalesce(arr.arrivals, 0),
               coalesce(arr.arrivals, 0) - coalesce(dep.departures, 0),
               round(dep.avg_duration_min, 2),
               coalesce(arr.morning_arr, 0) - coalesce(dep.morning_dep, 0)
        FROM stations s
        LEFT JOIN dep USING (station_id)
        LEFT JOIN arr USING (station_id)
        """,
        {"day": day},
    )
    con.execute("COMMIT")
    return _count(con, "daily_station_metrics", "metric_date", day)


def rebalancing_report(con: duckdb.DuckDBPyConnection, top_n: int = 10) -> pd.DataFrame:
    """Stations whose average daily net flow is furthest from zero.

    Negative avg_net_flow = the station drains (needs bikes delivered); positive = it fills up
    (bikes must be collected). ``imbalance_share`` relates the drift to station capacity.
    """
    return con.execute(
        """
        SELECT s.station_id, s.station_name, s.kind, s.capacity,
               count(*) AS days,
               round(avg(m.departures), 1) AS avg_departures,
               round(avg(m.net_flow), 1) AS avg_net_flow,
               round(avg(m.morning_net_flow), 1) AS avg_morning_net_flow,
               round(abs(avg(m.net_flow)) / s.capacity, 2) AS imbalance_share,
               CASE WHEN avg(m.net_flow) < 0 THEN 'deliver bikes' ELSE 'collect bikes' END
                   AS action
        FROM daily_station_metrics m JOIN stations s USING (station_id)
        GROUP BY s.station_id, s.station_name, s.kind, s.capacity
        ORDER BY abs(avg(m.net_flow)) DESC
        LIMIT ?
        """,
        [top_n],
    ).df()


def _count(con: duckdb.DuckDBPyConnection, table: str, col: str, day: date) -> int:
    return con.execute(f"SELECT count(*) FROM {table} WHERE {col} = ?", [day]).fetchone()[0]
