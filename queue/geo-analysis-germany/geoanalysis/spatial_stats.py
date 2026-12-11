"""Spatial autocorrelation without extra dependencies: queen contiguity, Moran's I and LISA.

Implemented with NumPy so the maths is visible (PySAL's ``esda`` gives the same numbers and
would be the choice in production).
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd


def queen_weights(gdf: gpd.GeoDataFrame, tolerance: float = 1.0) -> np.ndarray:
    """Row-standardised queen contiguity matrix (shared edge *or* corner = neighbour).

    A small buffer tolerance absorbs floating-point slivers between adjacent polygons.
    Islands (no neighbours) keep an all-zero row.
    """
    geoms = gdf.geometry.reset_index(drop=True)
    left, right = geoms.sindex.query(geoms.buffer(tolerance), predicate="intersects")
    mask = left != right
    n = len(geoms)
    w = np.zeros((n, n))
    w[left[mask], right[mask]] = 1.0
    w = np.maximum(w, w.T)
    row_sums = w.sum(axis=1, keepdims=True)
    return np.divide(w, row_sums, out=np.zeros_like(w), where=row_sums > 0)


@dataclass(frozen=True)
class MoranResult:
    i: float
    expected: float
    p_value: float
    z_score: float


def morans_i(values: np.ndarray, w: np.ndarray, permutations: int = 999, seed: int = 0) -> MoranResult:
    """Global Moran's I with a permutation pseudo p-value (one-sided towards the observed sign)."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    z = y - y.mean()
    s0 = w.sum()

    def stat(v: np.ndarray) -> float:
        return float(n / s0 * (v @ w @ v) / (v @ v))

    observed = stat(z)
    rng = np.random.default_rng(seed)
    sims = np.array([stat(rng.permutation(z)) for _ in range(permutations)])
    expected = -1.0 / (n - 1)
    # Count simulations at least as extreme in the observed direction (PySAL convention).
    larger = (sims >= observed).sum() if observed >= expected else (sims <= observed).sum()
    p = (larger + 1) / (permutations + 1)
    z_score = (observed - sims.mean()) / sims.std() if sims.std() > 0 else 0.0
    return MoranResult(i=observed, expected=expected, p_value=float(p), z_score=float(z_score))


def local_morans(
    values: np.ndarray, w: np.ndarray, permutations: int = 499, alpha: float = 0.05, seed: int = 0
) -> pd.DataFrame:
    """Local Moran's I (LISA) with conditional permutations.

    Returns per unit: ``local_i``, ``p_value`` and ``cluster`` in {HH, LL, HL, LH, ns}.
    ``LL`` = low value surrounded by low values: a cold spot.
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    z = (y - y.mean()) / y.std()
    lag = w @ z
    local_i = z * lag
    rng = np.random.default_rng(seed)
    p = np.ones(n)
    neighbours = [np.flatnonzero(row) for row in w]
    for i in range(n):
        k = len(neighbours[i])
        if k == 0:
            continue
        others = np.delete(z, i)
        weights = w[i, neighbours[i]]
        sims = np.array(
            [z[i] * (weights @ rng.choice(others, k, replace=False)) for _ in range(permutations)]
        )
        extreme = (sims >= local_i[i]).sum() if local_i[i] >= 0 else (sims <= local_i[i]).sum()
        p[i] = (extreme + 1) / (permutations + 1)
    quadrant = np.select(
        [(z > 0) & (lag > 0), (z < 0) & (lag < 0), (z > 0) & (lag < 0), (z < 0) & (lag > 0)],
        ["HH", "LL", "HL", "LH"],
        default="ns",
    )
    cluster = np.where(p <= alpha, quadrant, "ns")
    return pd.DataFrame({"local_i": local_i, "p_value": p, "cluster": cluster})
