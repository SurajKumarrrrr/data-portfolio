"""Earliest-arrival routing with the Connection Scan Algorithm (CSA).

Dibbelt et al., "Connection Scan Algorithm" (2013/2018). The timetable is a
list of elementary connections (one vehicle moving between two consecutive
stops) sorted by departure time; a single linear scan yields earliest arrival
times from one origin to every stop. Footpaths let passengers walk between
nearby stops when changing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gtfs_transit.geo import min_distance_m, to_local_xy

WALK_SPEED_MS = 1.2
WALK_DETOUR = 1.3


@dataclass
class Timetable:
    stop_ids: list[str]
    dep_stop: np.ndarray
    arr_stop: np.ndarray
    dep_t: np.ndarray
    arr_t: np.ndarray
    trip: np.ndarray
    footpaths: dict[int, list[tuple[int, int]]]


def build_timetable(stops: pd.DataFrame, stop_times: pd.DataFrame, trip_ids,
                    max_walk_m: float = 400) -> Timetable:
    """Turn stop_times of the active trips into sorted elementary connections."""
    st = stop_times[stop_times["trip_id"].isin(set(trip_ids))]
    st = st.dropna(subset=["departure_s"]).sort_values(["trip_id", "stop_sequence"])
    stop_ids = stops["stop_id"].tolist()
    index = {s: i for i, s in enumerate(stop_ids)}

    nxt = st.shift(-1)
    same = st["trip_id"].to_numpy() == nxt["trip_id"].to_numpy()
    conn = pd.DataFrame({
        "dep_stop": st["stop_id"].map(index).to_numpy()[same].astype("int64"),
        "arr_stop": nxt["stop_id"].map(index).to_numpy()[same].astype("int64"),
        "dep_t": st["departure_s"].to_numpy(dtype="int64")[same],
        "arr_t": nxt["arrival_s"].to_numpy()[same].astype("int64"),
        "trip": pd.factorize(st["trip_id"])[0][same],
    }).sort_values(["dep_t", "arr_t"], kind="stable")

    # Footpaths between distinct stops within max_walk_m (symmetric).
    x, y = to_local_xy(stops["stop_lat"], stops["stop_lon"])
    footpaths: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in range(len(stop_ids)):
        d = np.hypot(x - x[i], y - y[i])
        for j in np.flatnonzero((d <= max_walk_m) & (d > 0)):
            footpaths[i].append((int(j), int(d[j] * WALK_DETOUR / WALK_SPEED_MS)))

    return Timetable(stop_ids, conn["dep_stop"].to_numpy(), conn["arr_stop"].to_numpy(),
                     conn["dep_t"].to_numpy(), conn["arr_t"].to_numpy(),
                     conn["trip"].to_numpy(), dict(footpaths))


def earliest_arrival(tt: Timetable, origin: str, depart_s: int, horizon_s: int = 2 * 3600,
                     min_change_s: int = 120) -> pd.Series:
    """Minutes from `origin` (departing at depart_s) to every stop; inf if unreachable.

    `ready[s]` is when a passenger at s can board a *new* vehicle (arrival +
    change buffer). Staying seated on an already-boarded trip needs no buffer.
    """
    n = len(tt.stop_ids)
    arrival = np.full(n, np.inf)
    ready = np.full(n, np.inf)
    o = tt.stop_ids.index(origin)
    arrival[o] = ready[o] = depart_s
    for j, walk in tt.footpaths.get(o, []):
        arrival[j] = min(arrival[j], depart_s + walk)
        ready[j] = min(ready[j], depart_s + walk)
    boarded = np.zeros(int(tt.trip.max()) + 1 if tt.trip.size else 0, dtype=bool)
    end = depart_s + horizon_s

    start = int(np.searchsorted(tt.dep_t, depart_s, side="left"))
    for k in range(start, tt.dep_t.size):
        dep_t = tt.dep_t[k]
        if dep_t > end:
            break
        trip = tt.trip[k]
        if not boarded[trip]:
            if ready[tt.dep_stop[k]] > dep_t:
                continue
            boarded[trip] = True
        a, arr_t = tt.arr_stop[k], tt.arr_t[k]
        if arr_t < arrival[a]:
            arrival[a] = arr_t
            ready[a] = min(ready[a], arr_t + min_change_s)
            for j, walk in tt.footpaths.get(a, []):
                t = arr_t + walk
                if t < arrival[j]:
                    arrival[j] = t
                if t + min_change_s < ready[j]:
                    ready[j] = t + min_change_s
    minutes = (arrival - depart_s) / 60.0
    minutes[arrival > end] = np.inf
    return pd.Series(minutes, index=tt.stop_ids, name="travel_min")


def nearest_stop(stops: pd.DataFrame, lat: float, lon: float) -> str:
    """stop_id of the stop closest to a coordinate."""
    px, py = to_local_xy(np.array([lat]), np.array([lon]))
    qx, qy = to_local_xy(stops["stop_lat"], stops["stop_lon"])
    _, idx = min_distance_m(px, py, qx, qy)
    return str(stops["stop_id"].iloc[int(idx[0])])
