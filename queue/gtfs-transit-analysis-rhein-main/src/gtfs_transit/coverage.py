"""Population coverage: who lives within walking distance of (frequent) transit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gtfs_transit.geo import min_distance_m, to_local_xy

# Common planning rule of thumb: people walk further to rail than to a bus stop.
CATCHMENT_M = {"rail": 800, "other": 400}
HEADWAY_THRESHOLDS = [10, 15, 30]


def covered_mask(pop: pd.DataFrame, stops: pd.DataFrame) -> np.ndarray:
    """Boolean per resident point: inside the catchment of any of `stops`.

    Stops served by rail get the larger rail radius, all others the bus radius.
    """
    px, py = to_local_xy(pop["lat"], pop["lon"])
    mask = np.zeros(len(pop), dtype=bool)
    for is_rail, radius in ((True, CATCHMENT_M["rail"]), (False, CATCHMENT_M["other"])):
        sub = stops[stops["has_rail"] == is_rail]
        if sub.empty:
            continue
        qx, qy = to_local_xy(sub["stop_lat"], sub["stop_lon"])
        dist, _ = min_distance_m(px, py, qx, qy)
        mask |= dist <= radius
    return mask


def coverage_table(pop: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """Share of residents covered, per town and overall, at several service levels."""
    served = levels[levels["daily_departures"] > 0]
    cols = {"any_service": covered_mask(pop, served)}
    for h in HEADWAY_THRESHOLDS:
        cols[f"headway_le_{h}min"] = covered_mask(
            pop, served[served["best_headway_min"] <= h])
    flags = pd.DataFrame(cols, index=pop.index)
    weighted = flags.mul(pop["residents"], axis=0)
    weighted["town"] = pop["town"]
    weighted["residents"] = pop["residents"]
    by_town = weighted.groupby("town").sum()
    total = by_town.sum().to_frame("ALL").T
    table = pd.concat([by_town.sort_values("residents", ascending=False), total])
    shares = table[list(cols)].div(table["residents"], axis=0).round(3)
    shares.insert(0, "residents", table["residents"].astype(int))
    shares.index.name = "town"
    return shares.reset_index()


def accessibility_from_origin(pop: pd.DataFrame, stops: pd.DataFrame,
                              travel_min: pd.Series, walk_speed_ms: float = 1.2,
                              detour: float = 1.3, max_walk_m: float = 1200) -> np.ndarray:
    """Door-to-door minutes from the routing origin to every resident point.

    travel time to a stop + walk from that stop, minimised over all stops
    within `max_walk_m`. Unreachable points get +inf.
    """
    reach = stops.set_index("stop_id").join(travel_min.rename("tt"), how="inner")
    reach = reach[np.isfinite(reach["tt"])]
    px, py = to_local_xy(pop["lat"], pop["lon"])
    best = np.full(len(pop), np.inf)
    if reach.empty:
        return best
    qx, qy = to_local_xy(reach["stop_lat"], reach["stop_lon"])
    tt = reach["tt"].to_numpy()
    for start in range(0, len(pop), 4096):
        sl = slice(start, start + 4096)
        d = np.hypot(px[sl, None] - qx[None, :], py[sl, None] - qy[None, :])
        total = tt[None, :] + d * detour / walk_speed_ms / 60
        total[d > max_walk_m] = np.inf
        best[sl] = total.min(axis=1)
    return best
