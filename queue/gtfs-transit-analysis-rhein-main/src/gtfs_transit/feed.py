"""Loading GTFS feeds (directory or .zip) into typed pandas DataFrames."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_FILES = ("stops", "routes", "trips", "stop_times")
OPTIONAL_FILES = ("agency", "calendar", "calendar_dates")
REQUIRED_COLUMNS = {
    "stops": ["stop_id", "stop_name", "stop_lat", "stop_lon"],
    "routes": ["route_id", "route_type"],
    "trips": ["route_id", "service_id", "trip_id"],
    "stop_times": ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"],
    "calendar": ["service_id", "monday", "tuesday", "wednesday", "thursday", "friday",
                 "saturday", "sunday", "start_date", "end_date"],
    "calendar_dates": ["service_id", "date", "exception_type"],
}
ID_COLUMNS = {"stop_id", "route_id", "trip_id", "service_id", "agency_id", "parent_station"}


class FeedError(ValueError):
    """Raised when a feed is missing files or columns needed for analysis."""


@dataclass
class Feed:
    stops: pd.DataFrame
    routes: pd.DataFrame
    trips: pd.DataFrame
    stop_times: pd.DataFrame
    calendar: pd.DataFrame
    calendar_dates: pd.DataFrame
    agency: pd.DataFrame


def parse_gtfs_time(values: pd.Series) -> pd.Series:
    """Parse GTFS 'H:MM:SS' strings to seconds after service-day midnight.

    GTFS allows hours >= 24 for trips running past midnight, so this cannot
    use datetime parsing. Blank values become <NA> (allowed for untimed stops).
    """
    s = values.astype("string").str.strip()
    parts = s.str.extract(r"^(\d{1,3}):([0-5]\d):([0-5]\d)$")
    bad = s.notna() & (s != "") & parts[0].isna()
    if bad.any():
        examples = s[bad].head(3).tolist()
        raise FeedError(f"Unparseable GTFS times, e.g. {examples}")
    secs = parts[0].astype(float) * 3600 + parts[1].astype(float) * 60 + parts[2].astype(float)
    return secs.round().astype("Int64")


def _read_tables(source: Path) -> dict[str, pd.DataFrame]:
    names = REQUIRED_FILES + OPTIONAL_FILES
    tables: dict[str, pd.DataFrame] = {}

    def read(buf, name: str) -> pd.DataFrame:
        df = pd.read_csv(buf, dtype=str, keep_default_na=False, na_values=[""],
                         encoding="utf-8-sig")
        df.columns = [c.strip() for c in df.columns]
        return df

    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            members = {Path(m).stem: m for m in zf.namelist() if m.endswith(".txt")}
            for name in names:
                if name in members:
                    tables[name] = read(io.BytesIO(zf.read(members[name])), name)
    elif source.is_dir():
        for name in names:
            path = source / f"{name}.txt"
            if path.exists():
                tables[name] = read(path, name)
    else:
        raise FeedError(f"{source} is neither a GTFS directory nor a .zip file")
    return tables


def load_feed(source: str | Path) -> Feed:
    """Load and type a GTFS feed. Raises FeedError for structural problems."""
    tables = _read_tables(Path(source))
    missing = [n for n in REQUIRED_FILES if n not in tables]
    if missing:
        raise FeedError(f"Missing required GTFS files: {missing}")
    if "calendar" not in tables and "calendar_dates" not in tables:
        raise FeedError("Feed needs calendar.txt and/or calendar_dates.txt")
    for name, cols in REQUIRED_COLUMNS.items():
        if name in tables:
            absent = [c for c in cols if c not in tables[name].columns]
            if absent:
                raise FeedError(f"{name}.txt is missing columns {absent}")

    stops = tables["stops"].copy()
    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")

    routes = tables["routes"].copy()
    routes["route_type"] = pd.to_numeric(routes["route_type"], errors="coerce").astype("Int64")
    if "route_short_name" not in routes:
        routes["route_short_name"] = routes["route_id"]

    trips = tables["trips"].copy()
    if "direction_id" not in trips:
        trips["direction_id"] = "0"
    trips["direction_id"] = pd.to_numeric(trips["direction_id"], errors="coerce").fillna(0)
    trips["direction_id"] = trips["direction_id"].astype(int)

    st = tables["stop_times"].copy()
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce").astype("Int64")
    st["arrival_s"] = parse_gtfs_time(st["arrival_time"])
    st["departure_s"] = parse_gtfs_time(st["departure_time"])
    st["arrival_s"] = st["arrival_s"].fillna(st["departure_s"])
    st["departure_s"] = st["departure_s"].fillna(st["arrival_s"])
    st = st.sort_values(["trip_id", "stop_sequence"], kind="stable").reset_index(drop=True)

    empty_cal = pd.DataFrame(columns=REQUIRED_COLUMNS["calendar"])
    empty_cd = pd.DataFrame(columns=REQUIRED_COLUMNS["calendar_dates"])
    calendar = tables.get("calendar", empty_cal).copy()
    calendar_dates = tables.get("calendar_dates", empty_cd).copy()
    calendar_dates["exception_type"] = pd.to_numeric(calendar_dates["exception_type"])

    return Feed(stops=stops, routes=routes, trips=trips, stop_times=st,
                calendar=calendar, calendar_dates=calendar_dates,
                agency=tables.get("agency", pd.DataFrame()))


def clip_to_bbox(feed: Feed, bbox: tuple[float, float, float, float]) -> Feed:
    """Keep only stops inside bbox (min_lat, min_lon, max_lat, max_lon).

    Useful for cutting a state- or country-wide feed down to Rhein-Main.
    Trips that keep fewer than two stops are dropped.
    """
    lat, lon = feed.stops["stop_lat"], feed.stops["stop_lon"]
    inside = lat.between(bbox[0], bbox[2]) & lon.between(bbox[1], bbox[3])
    stops = feed.stops[inside]
    st = feed.stop_times[feed.stop_times["stop_id"].isin(stops["stop_id"])]
    counts = st.groupby("trip_id")["stop_id"].transform("size")
    st = st[counts >= 2].reset_index(drop=True)
    trips = feed.trips[feed.trips["trip_id"].isin(st["trip_id"])]
    routes = feed.routes[feed.routes["route_id"].isin(trips["route_id"])]
    return Feed(stops=stops.reset_index(drop=True), routes=routes.reset_index(drop=True),
                trips=trips.reset_index(drop=True), stop_times=st, calendar=feed.calendar,
                calendar_dates=feed.calendar_dates, agency=feed.agency)


MODE_NAMES = {0: "tram", 1: "subway", 2: "rail", 3: "bus"}


def mode_of(route_type: pd.Series) -> pd.Series:
    """Map basic and extended (HVT) GTFS route types to coarse mode names."""
    rt = route_type.astype("Int64")
    extended = np.select(
        [rt.between(100, 199), rt.between(400, 499), rt.between(700, 799),
         rt.between(900, 999)],
        ["rail", "subway", "bus", "tram"],
        default="other",
    )
    basic = rt.map(MODE_NAMES)
    return basic.fillna(pd.Series(extended, index=rt.index)).astype(str)
