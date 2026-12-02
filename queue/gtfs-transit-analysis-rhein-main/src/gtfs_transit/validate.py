"""Lightweight GTFS validation: referential integrity and timetable sanity.

Not a replacement for the MobilityData validator, but enough to stop an
analysis from silently running on a broken feed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from gtfs_transit.feed import Feed


@dataclass(frozen=True)
class Issue:
    severity: str  # "error" or "warning"
    check: str
    count: int
    message: str


def _dupes(df: pd.DataFrame, col: str, table: str) -> list[Issue]:
    n = int(df[col].duplicated().sum())
    if not n:
        return []
    return [Issue("error", f"unique_{table}_{col}", n, f"{n} duplicate {col} in {table}")]


def _orphans(child: pd.DataFrame, col: str, parent: pd.DataFrame, check: str) -> list[Issue]:
    n = int((~child[col].isin(parent[col])).sum())
    return [Issue("error", check, n, f"{n} rows reference unknown {col}")] if n else []


def validate_feed(feed: Feed, bbox: tuple[float, float, float, float] | None = None) -> list[Issue]:
    """Run all checks and return a list of issues (empty = clean)."""
    issues: list[Issue] = []
    issues += _dupes(feed.stops, "stop_id", "stops")
    issues += _dupes(feed.routes, "route_id", "routes")
    issues += _dupes(feed.trips, "trip_id", "trips")

    issues += _orphans(feed.trips, "route_id", feed.routes, "trips_route_fk")
    issues += _orphans(feed.stop_times, "trip_id", feed.trips, "stop_times_trip_fk")
    issues += _orphans(feed.stop_times, "stop_id", feed.stops, "stop_times_stop_fk")

    services = set(feed.calendar.get("service_id", [])) | set(
        feed.calendar_dates.get("service_id", []))
    n = int((~feed.trips["service_id"].isin(services)).sum())
    if n:
        issues.append(Issue("error", "trips_service_fk", n, f"{n} trips use undefined service_id"))

    bad_coords = feed.stops["stop_lat"].isna() | feed.stops["stop_lon"].isna()
    bad_coords |= ~feed.stops["stop_lat"].between(-90, 90)
    bad_coords |= ~feed.stops["stop_lon"].between(-180, 180)
    if bad_coords.any():
        k = int(bad_coords.sum())
        issues.append(Issue("error", "stop_coordinates", k, f"{k} stops with invalid coordinates"))
    elif bbox is not None:
        outside = ~(feed.stops["stop_lat"].between(bbox[0], bbox[2])
                    & feed.stops["stop_lon"].between(bbox[1], bbox[3]))
        if outside.any():
            k = int(outside.sum())
            issues.append(Issue("warning", "stops_in_bbox", k, f"{k} stops outside study area"))

    st = feed.stop_times
    untimed = st["departure_s"].isna()
    if untimed.any():
        k = int(untimed.sum())
        issues.append(Issue("warning", "untimed_stops", k, f"{k} stop_times without times"))
    timed = st[~untimed]
    same_trip = timed["trip_id"].eq(timed["trip_id"].shift())
    seq_bad = same_trip & (timed["stop_sequence"] <= timed["stop_sequence"].shift())
    if seq_bad.any():
        k = int(seq_bad.sum())
        issues.append(Issue("error", "stop_sequence_increasing", k,
                            f"{k} stop_times with non-increasing stop_sequence"))
    back_in_time = same_trip & (timed["arrival_s"] < timed["departure_s"].shift())
    if back_in_time.any():
        k = int(back_in_time.sum())
        issues.append(Issue("error", "times_non_decreasing", k,
                            f"{k} stop_times arrive before the previous departure"))
    dwell_neg = timed["departure_s"] < timed["arrival_s"]
    if dwell_neg.any():
        k = int(dwell_neg.sum())
        issues.append(Issue("error", "departure_after_arrival", k,
                            f"{k} stop_times depart before they arrive"))

    short = st.groupby("trip_id").size()
    k = int((short < 2).sum())
    if k:
        issues.append(Issue("warning", "trips_min_two_stops", k, f"{k} trips with < 2 stops"))
    unused = int((~feed.stops["stop_id"].isin(st["stop_id"])).sum())
    if unused:
        issues.append(Issue("warning", "unused_stops", unused, f"{unused} stops never served"))
    return issues


def has_errors(issues: list[Issue]) -> bool:
    return any(i.severity == "error" for i in issues)
