import numpy as np
import pytest

from geoanalysis.spatial_stats import local_morans, morans_i, queen_weights
from tests.conftest import grid


def test_queen_weights_on_grid():
    w = queen_weights(grid(3))
    binary = (w > 0).sum(axis=1)
    assert binary[4] == 8  # centre touches all others (edges + corners)
    assert binary[0] == 3  # corner cell
    assert binary[1] == 5  # edge cell
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.array_equal(w > 0, (w > 0).T)


def test_morans_i_detects_clustering_and_dispersion():
    g = grid(8)
    w = queen_weights(g)
    rows = np.repeat(np.arange(8), 8)
    clustered = (rows >= 4).astype(float)  # top half high, bottom half low
    stripes = (np.tile(np.arange(8), 8) % 2).astype(float)  # alternating columns
    pos = morans_i(clustered, w, permutations=199)
    assert pos.i > 0.5 and pos.p_value <= 0.01
    neg = morans_i(stripes, w, permutations=199)
    # Queen weights: 6 of 8 neighbours (left/right + diagonals) have the other value.
    assert neg.i < -0.2 and neg.p_value <= 0.01


def test_morans_i_random_is_near_expectation():
    w = queen_weights(grid(10))
    vals = np.random.default_rng(1).normal(size=100)
    res = morans_i(vals, w, permutations=199)
    assert res.expected == pytest.approx(-1 / 99)
    assert abs(res.i - res.expected) < 0.15
    assert res.p_value > 0.05


def test_local_morans_finds_cold_spot():
    g = grid(7)
    w = queen_weights(g)
    vals = np.random.default_rng(2).normal(0, 0.3, 49)
    cold = [0, 1, 2, 7, 8, 9, 14, 15, 16]  # 3x3 block in a corner
    vals[cold] -= 3
    lisa = local_morans(vals, w, permutations=199)
    assert (lisa.loc[8, "cluster"]) == "LL"
    assert set(lisa["cluster"]) <= {"HH", "LL", "HL", "LH", "ns"}
    assert (lisa.loc[cold, "cluster"] == "LL").sum() >= 5
