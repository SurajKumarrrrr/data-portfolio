"""Small geodesy helpers: haversine distances and a local metric projection."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0

# Reference point for the local projection (roughly Frankfurt city centre).
REF_LAT = 50.11
REF_LON = 8.68


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Works on scalars and numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def to_local_xy(lat, lon, ref_lat: float = REF_LAT, ref_lon: float = REF_LON):
    """Equirectangular projection to metres around a reference point.

    Accurate to well under 1 % within ~100 km, which is plenty for
    catchment radii of a few hundred metres in the Rhein-Main region.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    x = np.radians(lon - ref_lon) * EARTH_RADIUS_M * np.cos(np.radians(ref_lat))
    y = np.radians(lat - ref_lat) * EARTH_RADIUS_M
    return x, y


def offset_km(lat: float, lon: float, dx_km: float, dy_km: float) -> tuple[float, float]:
    """Move a coordinate by dx (east) / dy (north) kilometres."""
    dlat = np.degrees(dy_km * 1000 / EARTH_RADIUS_M)
    dlon = np.degrees(dx_km * 1000 / (EARTH_RADIUS_M * np.cos(np.radians(lat))))
    return float(lat + dlat), float(lon + dlon)


def min_distance_m(
    px: np.ndarray, py: np.ndarray, qx: np.ndarray, qy: np.ndarray, chunk: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    """For every point p, distance to and index of the nearest point q.

    Brute force in chunks: O(P*Q) but vectorised, fine for ~10^4 x 10^3.
    """
    best_d = np.full(px.shape[0], np.inf)
    best_i = np.full(px.shape[0], -1, dtype=int)
    if qx.size == 0:
        return best_d, best_i
    for start in range(0, px.shape[0], chunk):
        sl = slice(start, start + chunk)
        d = np.hypot(px[sl, None] - qx[None, :], py[sl, None] - qy[None, :])
        best_i[sl] = d.argmin(axis=1)
        best_d[sl] = d[np.arange(d.shape[0]), best_i[sl]]
    return best_d, best_i
