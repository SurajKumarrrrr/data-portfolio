"""Deterministic generator for a synthetic, RMV-style GTFS feed and population grid.

The network is *invented*: anchor stations sit at real Rhein-Main coordinates
so maps look familiar, but lines, intermediate stops, timetables and the
population layer are generated. Nothing here describes the real RMV network.
"""

from __future__ import annotations

import csv
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gtfs_transit.geo import haversine_m, offset_km

SEED = 42

# name -> (lat, lon, town)
ANCHORS: dict[str, tuple[float, float, str]] = {
    "Frankfurt Hbf": (50.1071, 8.6638, "Frankfurt"),
    "Frankfurt Hauptwache": (50.1140, 8.6787, "Frankfurt"),
    "Frankfurt Konstablerwache": (50.1146, 8.6870, "Frankfurt"),
    "Frankfurt Südbahnhof": (50.0995, 8.6863, "Frankfurt"),
    "Frankfurt West": (50.1188, 8.6394, "Frankfurt"),
    "Frankfurt Bockenheimer Warte": (50.1197, 8.6527, "Frankfurt"),
    "Frankfurt Ginnheim": (50.1427, 8.6497, "Frankfurt"),
    "Frankfurt Nordwestzentrum": (50.1590, 8.6330, "Frankfurt"),
    "Frankfurt Enkheim": (50.1330, 8.7520, "Frankfurt"),
    "Frankfurt Höchst": (50.1026, 8.5425, "Frankfurt"),
    "Frankfurt Flughafen": (50.0513, 8.5706, "Frankfurt"),
    "Frankfurt Sachsenhausen": (50.0960, 8.6700, "Frankfurt"),
    "Frankfurt Bornheim": (50.1290, 8.7110, "Frankfurt"),
    "Frankfurt Niederrad": (50.0820, 8.6290, "Frankfurt"),
    "Offenbach Marktplatz": (50.1046, 8.7650, "Offenbach"),
    "Hanau Hbf": (50.1210, 8.9290, "Hanau"),
    "Darmstadt Hbf": (49.8725, 8.6295, "Darmstadt"),
    "Darmstadt Luisenplatz": (49.8728, 8.6512, "Darmstadt"),
    "Wiesbaden Hbf": (50.0707, 8.2435, "Wiesbaden"),
    "Mainz Hbf": (50.0013, 8.2589, "Mainz"),
    "Bad Homburg Bahnhof": (50.2195, 8.6200, "Bad Homburg"),
    "Oberursel Bahnhof": (50.2030, 8.5770, "Oberursel"),
    "Friedberg Bahnhof": (50.3330, 8.7600, "Friedberg"),
}

# Modes map onto basic GTFS route_type codes.
ROUTE_TYPE = {"tram": 0, "subway": 1, "rail": 2, "bus": 3}
STOP_SPACING_M = {"rail": 3000, "subway": 800, "tram": 450, "bus": 450}
SPEED_KMH = {"rail": 60, "subway": 35, "tram": 20, "bus": 22}
DWELL_S = {"rail": 45, "subway": 25, "tram": 20, "bus": 20}
DETOUR = 1.15  # track/road length vs straight line

# (start_hour, end_hour, headway_minutes); hours > 24 follow GTFS convention.
PROFILES: dict[str, dict[str, list[tuple[float, float, int]]]] = {
    "rail": {
        "WD": [(4.5, 6, 30), (6, 9, 15), (9, 16, 30), (16, 19, 15), (19, 24, 30), (24, 25, 60)],
        "SA": [(5, 24, 30), (24, 25, 60)],
        "SU": [(6, 9, 60), (9, 24, 30), (24, 25, 60)],
    },
    "subway": {
        "WD": [(4.5, 6, 15), (6, 9, 5), (9, 16, 8), (16, 19, 5), (19, 21, 10), (21, 25, 15)],
        "SA": [(5, 9, 15), (9, 20, 8), (20, 25, 15)],
        "SU": [(6, 10, 15), (10, 20, 10), (20, 25, 15)],
    },
    "tram": {
        "WD": [(5, 6, 15), (6, 9, 8), (9, 16, 10), (16, 19, 8), (19, 24, 15)],
        "SA": [(5.5, 9, 15), (9, 20, 10), (20, 24, 15)],
        "SU": [(6.5, 10, 20), (10, 20, 15), (20, 24, 20)],
    },
    "bus": {
        "WD": [(5, 6, 30), (6, 9, 15), (9, 16, 20), (16, 19, 15), (19, 23, 30)],
        "SA": [(6, 20, 30), (20, 23, 60)],
        "SU": [(8, 20, 60)],
    },
}

# Road-based modes slow down in weekday rush hours.
PEAK_FACTOR = {"bus": 1.25, "tram": 1.10}
PEAK_WINDOWS = [(7, 9), (16, 19)]

SUFFIXES = [
    "Nord", "Süd", "Ost", "West", "Mitte", "Am Park", "Rathaus", "Schule", "Friedhof",
    "Waldstraße", "Lindenplatz", "Bahnstraße", "Gewerbegebiet", "Kirchplatz", "Am Markt",
    "Sportplatz", "Hauptstraße", "Mühle", "Brunnen", "Gartenstadt",
]

# A waypoint is an anchor name or (anchor, dx_km, dy_km, label) for an offset stop.
Waypoint = str | tuple[str, float, float, str]


@dataclass
class Line:
    route_id: str
    short_name: str
    mode: str
    waypoints: list[Waypoint]
    sunday: bool = True
    long_name: str = field(default="")


LINES: list[Line] = [
    Line("S1", "S1", "rail", ["Wiesbaden Hbf", "Frankfurt Höchst", "Frankfurt Hbf",
                              "Frankfurt Hauptwache", "Frankfurt Konstablerwache",
                              "Offenbach Marktplatz"]),
    Line("S3", "S3", "rail", ["Darmstadt Hbf", "Frankfurt Südbahnhof", "Frankfurt Hbf",
                              "Frankfurt Hauptwache", "Frankfurt Konstablerwache"]),
    Line("S5", "S5", "rail", ["Friedberg Bahnhof", "Bad Homburg Bahnhof", "Frankfurt West",
                              "Frankfurt Hbf"]),
    Line("S6", "S6", "rail", ["Oberursel Bahnhof", "Frankfurt West", "Frankfurt Hbf",
                              "Frankfurt Hauptwache", "Frankfurt Konstablerwache"]),
    Line("S8", "S8", "rail", ["Mainz Hbf", "Frankfurt Flughafen", "Frankfurt Hbf",
                              "Frankfurt Hauptwache", "Frankfurt Konstablerwache",
                              "Offenbach Marktplatz", "Hanau Hbf"]),
    Line("U1", "U1", "subway", ["Frankfurt Nordwestzentrum", "Frankfurt Ginnheim",
                                "Frankfurt Hauptwache", "Frankfurt Südbahnhof"]),
    Line("U2", "U2", "subway", ["Bad Homburg Bahnhof", "Frankfurt Nordwestzentrum",
                                "Frankfurt Hauptwache", "Frankfurt Südbahnhof"]),
    Line("U4", "U4", "subway", ["Frankfurt Bockenheimer Warte", "Frankfurt Hbf",
                                "Frankfurt Konstablerwache", "Frankfurt Bornheim",
                                "Frankfurt Enkheim"]),
    Line("T12", "12", "tram", ["Frankfurt Niederrad", "Frankfurt Sachsenhausen",
                               "Frankfurt Konstablerwache", "Frankfurt Bornheim"]),
    Line("T16", "16", "tram", ["Frankfurt Höchst", "Frankfurt West", "Frankfurt Hbf",
                               "Frankfurt Südbahnhof", "Offenbach Marktplatz"]),
    Line("B30", "30", "bus", ["Frankfurt Bornheim", ("Frankfurt Bornheim", 2.5, 2.0, "Seckbach"),
                              ("Frankfurt Bornheim", 4.5, 3.5, "Bergen")]),
    Line("B36", "36", "bus", ["Frankfurt Höchst", ("Frankfurt Höchst", -2.5, 2.5, "Sossenheim"),
                              ("Frankfurt Höchst", -4.5, 4.0, "Eschborn")], sunday=False),
    Line("B101", "101", "bus", [("Offenbach Marktplatz", -1.0, -3.5, "Lauterborn"),
                                "Offenbach Marktplatz",
                                ("Offenbach Marktplatz", 3.0, 1.5, "Bürgel")]),
    Line("B5", "5", "bus", [("Hanau Hbf", -2.0, -2.5, "Steinheim"), "Hanau Hbf",
                            ("Hanau Hbf", 1.5, 3.0, "Lamboy")]),
    Line("BH", "H", "bus", [("Darmstadt Luisenplatz", -3.5, 2.5, "Arheilgen"),
                            "Darmstadt Luisenplatz", "Darmstadt Hbf",
                            ("Darmstadt Hbf", -1.0, -3.5, "Eberstadt")]),
    Line("BK", "K", "bus", ["Darmstadt Luisenplatz", ("Darmstadt Luisenplatz", 3.5, -1.0,
                                                      "Kranichstein")], sunday=False),
    Line("B4", "4", "bus", [("Wiesbaden Hbf", -2.0, 3.0, "Dotzheim"), "Wiesbaden Hbf",
                            ("Wiesbaden Hbf", 3.0, 1.5, "Erbenheim")]),
    Line("B8", "8", "bus", [("Wiesbaden Hbf", 0.5, 4.0, "Sonnenberg"), "Wiesbaden Hbf",
                            ("Wiesbaden Hbf", -1.5, -4.0, "Biebrich")], sunday=False),
    Line("B54", "54", "bus", [("Mainz Hbf", -3.0, 0.5, "Gonsenheim"), "Mainz Hbf",
                              ("Mainz Hbf", 2.0, -3.5, "Hechtsheim")]),
    Line("B261", "261", "bus", ["Bad Homburg Bahnhof", ("Bad Homburg Bahnhof", 2.0, 2.5,
                                                         "Gonzenheim"),
                                ("Bad Homburg Bahnhof", 4.0, 0.5, "Ober-Erlenbach")],
         sunday=False),
]

SERVICES = {"WD": "1111100", "SA": "0000010", "SU": "0000001"}
FEED_START, FEED_END = "20261201", "20270630"
# Public holidays in Hessen inside the feed window run Sunday service.
HOLIDAYS = ["20261225", "20261226", "20270101", "20270326", "20270329"]

# Synthetic population: town -> (centre anchor, residents, spread sigma km)
TOWNS = {
    "Frankfurt": ("Frankfurt Hauptwache", 770_000, 4.5),
    "Wiesbaden": ("Wiesbaden Hbf", 285_000, 3.5),
    "Mainz": ("Mainz Hbf", 220_000, 3.0),
    "Darmstadt": ("Darmstadt Luisenplatz", 160_000, 3.0),
    "Offenbach": ("Offenbach Marktplatz", 132_000, 2.0),
    "Hanau": ("Hanau Hbf", 100_000, 2.5),
    "Bad Homburg": ("Bad Homburg Bahnhof", 54_000, 1.8),
    "Oberursel": ("Oberursel Bahnhof", 46_000, 1.5),
    "Friedberg": ("Friedberg Bahnhof", 29_000, 1.3),
}
RURAL_RESIDENTS = 300_000
RESIDENTS_PER_POINT = 100
BBOX = (49.80, 8.15, 50.38, 9.00)  # min_lat, min_lon, max_lat, max_lon


def _seed_for(key: str) -> int:
    """Stable per-key seed (Python's hash() is salted per process)."""
    return (zlib.crc32(key.encode()) + SEED) % (2**32)


class _StopRegistry:
    """Creates stops once and hands out stable ids; shared segments reuse stops."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.by_name: dict[str, str] = {}
        self.segments: dict[tuple[str, str, str], list[str]] = {}

    def _nearest_town(self, lat: float, lon: float) -> str:
        best = min(ANCHORS.values(), key=lambda a: haversine_m(lat, lon, a[0], a[1]))
        return best[2]

    def add(self, name: str, lat: float, lon: float) -> str:
        if name in self.by_name:
            return self.by_name[name]
        stop_id = f"S{len(self.rows) + 1:04d}"
        self.rows.append(
            {"stop_id": stop_id, "stop_name": name, "stop_lat": round(lat, 6),
             "stop_lon": round(lon, 6)}
        )
        self.by_name[name] = stop_id
        return stop_id

    def _row(self, stop_id: str) -> dict:
        return self.rows[int(stop_id[1:]) - 1]

    def get(self, stop_id: str) -> tuple[str, float, float]:
        row = self._row(stop_id)
        return stop_id, row["stop_lat"], row["stop_lon"]

    def name(self, stop_id: str) -> str:
        return self._row(stop_id)["stop_name"]

    def waypoint(self, wp: Waypoint) -> tuple[str, float, float]:
        if isinstance(wp, str):
            lat, lon, _ = ANCHORS[wp]
            return self.add(wp, lat, lon), lat, lon
        anchor, dx, dy, label = wp
        lat, lon = offset_km(ANCHORS[anchor][0], ANCHORS[anchor][1], dx, dy)
        name = f"{ANCHORS[anchor][2]}-{label}"
        return self.add(name, lat, lon), lat, lon

    def _unique_name(self, town: str, rng: np.random.Generator) -> str:
        for suffix in rng.permutation(SUFFIXES):
            name = f"{town} {suffix}"
            if name not in self.by_name:
                return name
        n = 2
        while f"{town} Halt {n}" in self.by_name:
            n += 1
        return f"{town} Halt {n}"

    def segment(self, mode: str, a: tuple[str, float, float],
                b: tuple[str, float, float]) -> list[str]:
        """Intermediate stops between a and b (in a->b order), reused across lines."""
        spacing_class = "rail" if mode == "rail" else "street"
        key = (spacing_class, *sorted((a[0], b[0])))
        if key not in self.segments:
            first, last = (a, b) if a[0] <= b[0] else (b, a)
            dist = float(haversine_m(first[1], first[2], last[1], last[2]))
            n_mid = max(0, round(dist / STOP_SPACING_M[mode]) - 1)
            rng = np.random.default_rng(_seed_for("|".join(key)))
            ids = []
            for k in range(1, n_mid + 1):
                f = k / (n_mid + 1)
                lat = first[1] + f * (last[1] - first[1]) + rng.normal(0, 0.0012)
                lon = first[2] + f * (last[2] - first[2]) + rng.normal(0, 0.0018)
                name = self._unique_name(self._nearest_town(lat, lon), rng)
                ids.append(self.add(name, lat, lon))
            self.segments[key] = ids
        ids = self.segments[key]
        return ids if a[0] <= b[0] else ids[::-1]


def _departures(profile: list[tuple[float, float, int]], offset_min: int) -> list[int]:
    """Departure times (seconds after midnight) following a headway profile."""
    out: list[int] = []
    t = profile[0][0] * 60 + offset_min
    end = profile[-1][1] * 60
    while t < end:
        band = next((b for b in profile if b[0] * 60 <= t < b[1] * 60), None)
        if band is None:
            break
        out.append(int(t * 60))
        t += band[2]
    return out


def _is_peak(seconds: int, service: str) -> bool:
    hour = seconds / 3600
    return service == "WD" and any(lo <= hour < hi for lo, hi in PEAK_WINDOWS)


def fmt_time(seconds: int) -> str:
    """Seconds after midnight -> GTFS HH:MM:SS (hours may exceed 24)."""
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_feed() -> dict[str, pd.DataFrame]:
    """Build all GTFS tables in memory. Fully deterministic."""
    reg = _StopRegistry()
    routes, trips, stop_times = [], [], []

    for line in LINES:
        anchors = [reg.waypoint(wp) for wp in line.waypoints]
        pattern: list[tuple[str, float, float]] = [anchors[0]]
        for a, b in zip(anchors, anchors[1:], strict=False):
            pattern.extend(reg.get(sid) for sid in reg.segment(line.mode, a, b))
            pattern.append(b)
        first_name = reg.name(pattern[0][0])
        last_name = reg.name(pattern[-1][0])
        routes.append({
            "route_id": line.route_id, "agency_id": "RMST",
            "route_short_name": line.short_name,
            "route_long_name": line.long_name or f"{first_name} - {last_name}",
            "route_type": ROUTE_TYPE[line.mode],
        })

        seg_m = [
            float(haversine_m(p[1], p[2], q[1], q[2])) * DETOUR
            for p, q in zip(pattern, pattern[1:], strict=False)
        ]
        offset = _seed_for(line.route_id) % 7
        for service, profile in PROFILES[line.mode].items():
            if service == "SU" and not line.sunday:
                continue
            for direction in (0, 1):
                stops = pattern if direction == 0 else pattern[::-1]
                legs = seg_m if direction == 0 else seg_m[::-1]
                for k, dep in enumerate(_departures(profile, offset + 2 * direction)):
                    trip_id = f"{line.route_id}_{service}_{direction}_{k:03d}"
                    trips.append({"route_id": line.route_id, "service_id": service,
                                  "trip_id": trip_id, "direction_id": direction,
                                  "trip_headsign": reg.name(stops[-1][0])})
                    factor = PEAK_FACTOR.get(line.mode, 1.0) if _is_peak(dep, service) else 1.0
                    t = float(dep)
                    for seq, stop in enumerate(stops):
                        if seq > 0:
                            run = legs[seq - 1] / (SPEED_KMH[line.mode] / 3.6) * factor
                            t += run + DWELL_S[line.mode]
                        hhmmss = fmt_time(round(t / 60) * 60)
                        stop_times.append({"trip_id": trip_id, "arrival_time": hhmmss,
                                           "departure_time": hhmmss, "stop_id": stop[0],
                                           "stop_sequence": seq + 1})

    calendar = [
        {"service_id": sid, **dict(zip(
            ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"],
            map(int, days), strict=True)), "start_date": FEED_START, "end_date": FEED_END}
        for sid, days in SERVICES.items()
    ]
    calendar_dates = []
    for day in HOLIDAYS:
        weekday = pd.Timestamp(day).dayofweek
        regular = "WD" if weekday < 5 else ("SA" if weekday == 5 else "SU")
        if regular != "SU":
            calendar_dates.append({"service_id": regular, "date": day, "exception_type": 2})
            calendar_dates.append({"service_id": "SU", "date": day, "exception_type": 1})

    agency = [{"agency_id": "RMST", "agency_name": "Rhein-Main Synthetic Transit",
               "agency_url": "https://example.org", "agency_timezone": "Europe/Berlin"}]
    return {
        "agency": pd.DataFrame(agency),
        "stops": pd.DataFrame(reg.rows),
        "routes": pd.DataFrame(routes),
        "trips": pd.DataFrame(trips),
        "stop_times": pd.DataFrame(stop_times),
        "calendar": pd.DataFrame(calendar),
        "calendar_dates": pd.DataFrame(calendar_dates),
    }


def write_feed(out_dir: Path) -> Path:
    """Write the synthetic feed as GTFS .txt files into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in build_feed().items():
        df.to_csv(out_dir / f"{name}.txt", index=False, quoting=csv.QUOTE_MINIMAL)
    return out_dir


def build_population() -> pd.DataFrame:
    """Synthetic resident points (each = RESIDENTS_PER_POINT people)."""
    rng = np.random.default_rng(SEED)
    frames = []
    for town, (anchor, residents, sigma) in TOWNS.items():
        n = residents // RESIDENTS_PER_POINT
        lat0, lon0, _ = ANCHORS[anchor]
        dx = rng.normal(0, sigma, n)
        dy = rng.normal(0, sigma, n)
        lat = lat0 + np.degrees(dy * 1000 / 6_371_000)
        lon = lon0 + np.degrees(dx * 1000 / (6_371_000 * np.cos(np.radians(lat0))))
        frames.append(pd.DataFrame({"lat": lat, "lon": lon, "town": town}))
    n_rural = RURAL_RESIDENTS // RESIDENTS_PER_POINT
    frames.append(pd.DataFrame({
        "lat": rng.uniform(BBOX[0], BBOX[2], n_rural),
        "lon": rng.uniform(BBOX[1], BBOX[3], n_rural),
        "town": "rural",
    }))
    pop = pd.concat(frames, ignore_index=True)
    pop["residents"] = RESIDENTS_PER_POINT
    return pop
