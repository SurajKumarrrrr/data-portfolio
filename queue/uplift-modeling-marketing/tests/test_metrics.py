import numpy as np
import pytest

from uplift.metrics import decile_table, qini_coefficient, qini_curve, uplift_at_k


@pytest.fixture
def toy():
    # 4 persuadables (treated convert, control don't) followed by 4 sure-things-or-nothing.
    treatment = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y = np.array([1, 0, 1, 0, 0, 0, 1, 1])
    perfect = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    return treatment, y, perfect


def test_qini_curve_endpoints(toy):
    t, y, score = toy
    x, q = qini_curve(score, t, y, n_points=9)
    assert x[0] == 0 and x[-1] == 1
    assert q[0] == 0
    # overall: treated 3/4 converted, control 1/4 -> 3 - 1 * 4/4 = 2 incremental of 8
    assert q[-1] == pytest.approx(2 / 8)


def test_qini_curve_hand_computed_point(toy):
    t, y, score = toy
    _, q = qini_curve(score, t, y, n_points=9)
    # top 4: treated 2 conv of 2, control 0 of 2 -> Q = 2
    assert q[4] == pytest.approx(2 / 8)


def test_good_ranking_beats_reversed(toy):
    t, y, score = toy
    assert qini_coefficient(score, t, y) > 0
    assert qini_coefficient(score, t, y) > qini_coefficient(-score, t, y)


def test_random_scores_have_near_zero_qini():
    rng = np.random.default_rng(0)
    n = 20_000
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.1 + 0.05 * t).astype(int)
    assert abs(qini_coefficient(rng.random(n), t, y)) < 0.003


def test_uplift_at_k(toy):
    t, y, score = toy
    assert uplift_at_k(score, t, y, 0.5) == pytest.approx(1.0)
    assert uplift_at_k(score, t, y, 1.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        uplift_at_k(score, t, y, 0)


def test_uplift_at_k_single_arm_returns_nan():
    assert np.isnan(uplift_at_k(np.array([2.0, 1.0]), np.array([1, 1]), np.array([1, 0]), 1.0))


def test_decile_table_shape_and_order():
    rng = np.random.default_rng(1)
    n = 5_000
    score = rng.random(n)
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.05 + 0.2 * score * t).astype(int)
    table = decile_table(score, t, y, true_uplift=0.2 * score)
    assert list(table["decile"]) == list(range(1, 11))
    assert table["n"].sum() == n
    assert table["mean_pred_uplift"].is_monotonic_decreasing
    assert table["true_uplift"].iloc[0] > table["true_uplift"].iloc[-1]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        qini_curve(np.zeros(3), np.zeros(2), np.zeros(3))
