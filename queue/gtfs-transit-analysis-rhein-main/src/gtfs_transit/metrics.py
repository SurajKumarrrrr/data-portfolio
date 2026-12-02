"""Service-level metrics computed with DuckDB SQL over the active service day."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from gtfs_transit.feed import Feed, mode_of
from gtfs_transit.service import active_trips

SQL_DIR = Path(__file__).parent / "sql"
MODE_ORDER = ["rail", "subway", "tram", "bus", "other"]
# Upper bounds (minutes) of headway bands used for maps and coverage.
HEADWAY_BANDS = [(5, "<=5 min"), (10, "<=10 min"), (15, "<=15 min"), (30, "<=30 min")]


def _sql(name: str) -> str:
    return (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")


def connect(feed: Feed, date: dt.date) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with the feed's tables, restricted to trips running on `date`."""
    con = duckdb.connect()
    routes = feed.routes.assign(mode=mode_of(feed.routes["route_type"]))
    st = feed.stop_times[["trip_id", "stop_id", "stop_sequence", "arrival_s", "departure_s"]]
    st = st.dropna(subset=["departure_s"]).astype(
        {"stop_sequence": "int64", "arrival_s": "int64", "departure_s": "int64"})
    trips = active_trips(feed, date)[["trip_id", "route_id", "service_id", "direction_id"]]
    con.register("stops", feed.stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]])
    con.register("routes", routes[["route_id", "route_short_name", "route_type", "mode"]])
    con.register("trips_active", trips)
    con.register("stop_times", st)
    return con


def departures_by_hour(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(_sql("departures_by_hour")).df()


def route_headways(con: duckdb.DuckDBPyConnection, start_h: int = 7,
                   end_h: int = 19) -> pd.DataFrame:
    return con.execute(_sql("headways"), [start_h * 3600, end_h * 3600]).df()


def route_stats(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(_sql("route_stats")).df()


def headway_band(minutes: float) -> str:
    """Bucket a headway into a readable band label."""
    if minutes is None or not np.isfinite(minutes):
        return "no daytime service"
    for upper, label in HEADWAY_BANDS:
        if minutes <= upper:
            return label
    return ">30 min"


def stop_service_levels(feed: Feed, deps: pd.DataFrame, headways: pd.DataFrame) -> pd.DataFrame:
    """One row per stop: daily departures, modes served and best daytime headway.

    `best_headway_min` is the shortest median headway of any single
    route-direction in the analysis window - i.e. "how long do I wait for my
    most frequent line", not a combined frequency over overlapping lines.
    """
    daily = deps.groupby("stop_id")["departures"].sum().rename("daily_departures")
    modes = (deps.assign(rank=deps["mode"].map({m: i for i, m in enumerate(MODE_ORDER)}))
             .sort_values("rank").groupby("stop_id")["mode"]
             .agg(lambda s: ",".join(dict.fromkeys(s))).rename("modes"))
    best = headways.groupby("stop_id")["median_headway_min"].min().rename("best_headway_min")
    out = feed.stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]].set_index("stop_id")
    out = out.join(daily).join(modes).join(best).reset_index()
    out["daily_departures"] = out["daily_departures"].fillna(0).astype(int)
    out["modes"] = out["modes"].fillna("")
    out["has_rail"] = out["modes"].str.contains("rail")
    out["headway_band"] = out["best_headway_min"].map(headway_band)
    return out


def hourly_by_mode(deps: pd.DataFrame) -> pd.DataFrame:
    """Network-wide departures per hour (rows) and mode (columns)."""
    table = deps.pivot_table(index="hour", columns="mode", values="departures",
                             aggfunc="sum", fill_value=0)
    cols = [m for m in MODE_ORDER if m in table.columns]
    return table[cols]
