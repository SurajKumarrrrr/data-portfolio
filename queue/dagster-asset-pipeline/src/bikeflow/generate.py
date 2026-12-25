"""Deterministic synthetic bike-sharing data (Frankfurt-style stations, fictional trips).

Every day is generated from its own seed (base seed + date ordinal), so re-running a single
partition always yields exactly the same rows. A small share of rows is deliberately broken
(missing end station, negative duration, duplicated trip id) to exercise the cleaning layer.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

# (name, lat, lon, kind) - kind drives the commute pattern
STATIONS: list[tuple[str, float, float, str]] = [
    ("Hauptbahnhof", 50.1070, 8.6630, "hub"),
    ("Konstablerwache", 50.1146, 8.6870, "hub"),
    ("Hauptwache", 50.1138, 8.6788, "business"),
    ("Willy-Brandt-Platz", 50.1090, 8.6740, "business"),
    ("Messe", 50.1120, 8.6430, "business"),
    ("Westend Campus", 50.1270, 8.6670, "business"),
    ("Bankenviertel Taunusanlage", 50.1130, 8.6690, "business"),
    ("Ostend EZB", 50.1095, 8.7030, "business"),
    ("Gateway Gardens", 50.0590, 8.5950, "business"),
    ("Bockenheimer Warte", 50.1200, 8.6520, "business"),
    ("Riedberg Campus", 50.1720, 8.6300, "business"),
    ("Niederrad Bürostadt", 50.0800, 8.6330, "business"),
    ("Sachsenhausen Nord", 50.1010, 8.6850, "residential"),
    ("Sachsenhausen Süd", 50.0930, 8.6800, "residential"),
    ("Nordend Ost", 50.1290, 8.6950, "residential"),
    ("Nordend West", 50.1280, 8.6820, "residential"),
    ("Bornheim Mitte", 50.1290, 8.7110, "residential"),
    ("Bockenheim Leipziger Str.", 50.1210, 8.6420, "residential"),
    ("Gallus", 50.1030, 8.6390, "residential"),
    ("Europaviertel", 50.1060, 8.6400, "residential"),
    ("Rödelheim", 50.1250, 8.6110, "residential"),
    ("Bornheim Seckbacher Ldstr.", 50.1340, 8.7210, "residential"),
    ("Fechenheim", 50.1250, 8.7550, "residential"),
    ("Höchst", 50.1010, 8.5440, "residential"),
    ("Griesheim", 50.0950, 8.5960, "residential"),
    ("Eckenheim", 50.1450, 8.6870, "residential"),
    ("Dornbusch", 50.1400, 8.6700, "residential"),
    ("Oberrad", 50.1000, 8.7230, "residential"),
    ("Niederrad", 50.0830, 8.6460, "residential"),
    ("Hausen", 50.1350, 8.6290, "residential"),
    ("Mainufer Eiserner Steg", 50.1080, 8.6830, "leisure"),
    ("Palmengarten", 50.1230, 8.6580, "leisure"),
    ("Zoo", 50.1170, 8.6990, "leisure"),
    ("Stadtwald Oberforsthaus", 50.0800, 8.6600, "leisure"),
    ("Grüneburgpark", 50.1270, 8.6610, "leisure"),
    ("Osthafen", 50.1110, 8.7240, "leisure"),
]

# hourly departure profile (sums to 1 after normalisation): commute peaks at 8h and 17-18h
_HOURLY = np.array(
    [2, 1, 1, 1, 1, 3, 8, 20, 30, 18, 12, 12, 14, 13, 12, 14, 20, 30, 26, 16, 12, 9, 6, 4],
    dtype=float,
)
HOURLY_PROFILE = _HOURLY / _HOURLY.sum()

_KIND_WEIGHT = {"hub": 3.0, "business": 1.6, "residential": 1.0, "leisure": 1.1}


def stations_frame() -> pd.DataFrame:
    """Return the station dimension as a DataFrame with integer ids starting at 1."""
    df = pd.DataFrame(STATIONS, columns=["station_name", "lat", "lon", "kind"])
    df.insert(0, "station_id", range(1, len(df) + 1))
    df["capacity"] = df["kind"].map({"hub": 40, "business": 24, "residential": 20, "leisure": 16})
    return df


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _destination_weights(kinds: np.ndarray, hour: int) -> np.ndarray:
    """Station attractiveness as a destination at a given hour (commute asymmetry)."""
    base = np.array([_KIND_WEIGHT[k] for k in kinds])
    if 6 <= hour <= 10:  # morning: residential -> business
        boost = np.where(kinds == "business", 2.2, np.where(kinds == "residential", 0.5, 1.0))
    elif 16 <= hour <= 20:  # evening: business -> residential / leisure
        boost = np.where(kinds == "residential", 2.0, np.where(kinds == "business", 0.5, 1.2))
    else:
        boost = np.ones_like(base)
    w = base * boost
    return w / w.sum()


def _origin_weights(kinds: np.ndarray, hour: int) -> np.ndarray:
    base = np.array([_KIND_WEIGHT[k] for k in kinds])
    if 6 <= hour <= 10:
        boost = np.where(kinds == "residential", 2.2, np.where(kinds == "business", 0.5, 1.0))
    elif 16 <= hour <= 20:
        boost = np.where(kinds == "business", 2.2, np.where(kinds == "residential", 0.6, 1.0))
    else:
        boost = np.ones_like(base)
    w = base * boost
    return w / w.sum()


def expected_trip_volume(day: date) -> float:
    """Mean number of trips on a day: weekday effect plus a smooth seasonal curve."""
    weekday_factor = 1.0 if day.weekday() < 5 else 0.75
    season = 1.0 + 0.35 * math.sin(2 * math.pi * (day.timetuple().tm_yday - 100) / 365)
    return 1400.0 * weekday_factor * season


def generate_trips(day: date, seed: int = 42, dirty_rate: float = 0.015) -> pd.DataFrame:
    """Generate the raw trip log for one calendar day (local Europe/Berlin time, naive)."""
    rng = np.random.default_rng(seed + day.toordinal())
    st = stations_frame()
    ids = st["station_id"].to_numpy()
    kinds = st["kind"].to_numpy()
    lat = st["lat"].to_numpy()
    lon = st["lon"].to_numpy()

    n = int(rng.poisson(expected_trip_volume(day)))
    hours = rng.choice(24, size=n, p=HOURLY_PROFILE)
    rows = []
    start_of_day = datetime(day.year, day.month, day.day)
    for i, hour in enumerate(hours):
        o = rng.choice(len(ids), p=_origin_weights(kinds, int(hour)))
        d_w = _destination_weights(kinds, int(hour)).copy()
        d_w[o] *= 0.15  # round trips are rare
        d = rng.choice(len(ids), p=d_w / d_w.sum())
        km = haversine_km(lat[o], lon[o], lat[d], lon[d]) if o != d else rng.uniform(1.0, 4.0)
        speed_kmh = rng.normal(14.0, 2.5)
        minutes = max(2.0, km / max(speed_kmh, 6.0) * 60 + rng.gamma(2.0, 1.5))
        started = start_of_day + timedelta(hours=int(hour), seconds=float(rng.uniform(0, 3600)))
        ended = started + timedelta(minutes=float(minutes))
        rows.append(
            {
                "trip_id": f"{day:%Y%m%d}-{i:05d}",
                "start_station_id": int(ids[o]),
                "end_station_id": int(ids[d]),
                "started_at": started.replace(microsecond=0),
                "ended_at": ended.replace(microsecond=0),
                "bike_id": int(rng.integers(1000, 1600)),
            }
        )
    df = pd.DataFrame(rows)
    df["end_station_id"] = df["end_station_id"].astype("Int64")
    return _inject_dirty_rows(df, rng, dirty_rate)


def _inject_dirty_rows(df: pd.DataFrame, rng: np.random.Generator, rate: float) -> pd.DataFrame:
    """Corrupt a small, deterministic share of rows in three realistic ways."""
    if df.empty or rate <= 0:
        return df
    n_bad = max(3, int(len(df) * rate))
    idx = rng.choice(len(df), size=n_bad, replace=False)
    thirds = np.array_split(idx, 3)
    df.loc[thirds[0], "end_station_id"] = pd.NA  # bike never docked / lost GPS
    # clock skew: end before start
    df.loc[thirds[1], "ended_at"] = df.loc[thirds[1], "started_at"] - pd.Timedelta(minutes=5)
    dupes = df.loc[thirds[2]].copy()  # at-least-once delivery from the source system
    return pd.concat([df, dupes], ignore_index=True)
