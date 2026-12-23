import numpy as np
import pandas as pd
import pytest

from invsim.classify import abc_classes, adi_cv2, syntetos_boylan
from invsim.data import make_catalog, make_demand, simulate_pattern


def test_data_is_deterministic():
    cat = make_catalog(5, seed=7)
    a = make_demand(cat, 30, seed=7)
    b = make_demand(make_catalog(5, seed=7), 30, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 150
    assert (a["demand"] >= 0).all()


def test_unknown_pattern_raises():
    with pytest.raises(ValueError):
        simulate_pattern("seasonal", 10, np.random.default_rng(0))


@pytest.mark.parametrize("pattern", ["smooth", "erratic", "intermittent", "lumpy"])
def test_generator_patterns_are_recovered_by_classifier(pattern):
    rng = np.random.default_rng(1)
    series = simulate_pattern(pattern, 365, rng)
    assert syntetos_boylan(series) == pattern


def test_adi_cv2_known_values():
    adi, cv2 = adi_cv2(np.array([0, 4, 0, 4, 0, 4]))
    assert adi == pytest.approx(2.0)
    assert cv2 == pytest.approx(0.0)
    assert adi_cv2(np.zeros(5))[0] == float("inf")


def test_syntetos_boylan_quadrants():
    assert syntetos_boylan(np.full(10, 5)) == "smooth"
    assert syntetos_boylan(np.array([1, 20, 1, 30, 2, 1, 40, 1])) == "erratic"
    assert syntetos_boylan(np.array([0, 0, 5, 0, 0, 5, 0, 6])) == "intermittent"
    assert syntetos_boylan(np.array([0, 0, 1, 0, 0, 40, 0, 2])) == "lumpy"


def test_abc_pareto_split():
    values = pd.Series([700, 150, 80, 40, 20, 10], index=list("abcdef"))
    classes = abc_classes(values)
    assert classes.to_dict() == {"a": "A", "b": "A", "c": "B", "d": "B", "e": "C", "f": "C"}
