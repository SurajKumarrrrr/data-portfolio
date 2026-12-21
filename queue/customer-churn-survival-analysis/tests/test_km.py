import numpy as np
import pytest
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from churnsurv.km import kaplan_meier, logrank_test


@pytest.fixture
def small_sample():
    rng = np.random.default_rng(7)
    t = rng.exponential(10, size=300).round(1)  # rounding creates tied times
    c = rng.uniform(0, 20, size=300).round(1)
    dur = np.minimum(t, c)
    ev = (t <= c).astype(int)
    grp = rng.choice(["a", "b", "c"], size=300)
    return dur, ev, grp


def test_textbook_example():
    # durations 1,2,2,3(censored),4 -> S(1)=0.8, S(2)=0.8*1/4=0.2... check by hand
    km = kaplan_meier(np.array([1, 2, 2, 3, 4]), np.array([1, 1, 1, 0, 1]))
    np.testing.assert_allclose(km.table["survival"], [0.8, 0.8 * 2 / 4, 0.0])
    assert km.table["n_at_risk"].tolist() == [5, 4, 1]
    assert km.median == 2


def test_matches_lifelines(small_sample):
    dur, ev, _ = small_sample
    ours = kaplan_meier(dur, ev)
    ref = KaplanMeierFitter().fit(dur, ev)
    grid = np.linspace(0, 19, 40)
    np.testing.assert_allclose(
        ours.survival_at(grid), ref.survival_function_at_times(grid).to_numpy(), atol=1e-12
    )
    assert ours.median == pytest.approx(ref.median_survival_time_)


def test_confidence_interval_matches_lifelines(small_sample):
    dur, ev, _ = small_sample
    ours = kaplan_meier(dur, ev).table.set_index("time")
    ci = KaplanMeierFitter().fit(dur, ev).confidence_interval_.loc[ours.index]
    np.testing.assert_allclose(ours["ci_lower"], ci.iloc[:, 0], atol=1e-8)
    np.testing.assert_allclose(ours["ci_upper"], ci.iloc[:, 1], atol=1e-8)


def test_rmst_no_events_equals_horizon():
    km = kaplan_meier(np.array([5.0, 6.0, 7.0]), np.array([1, 0, 0]))
    # S = 1 until t=5, then 2/3
    assert km.rmst(10.0) == pytest.approx(5 + 5 * 2 / 3)
    assert km.median == float("inf")


def test_logrank_matches_lifelines(small_sample):
    dur, ev, grp = small_sample
    ours = logrank_test(dur, ev, grp)
    ref = multivariate_logrank_test(dur, grp, ev)
    assert ours.statistic == pytest.approx(ref.test_statistic, rel=1e-9)
    assert ours.p_value == pytest.approx(ref.p_value, rel=1e-6)
    assert ours.dof == 2
    assert sum(ours.observed.values()) == pytest.approx(sum(ours.expected.values()))


def test_logrank_detects_difference():
    rng = np.random.default_rng(1)
    dur = np.concatenate([rng.exponential(5, 400), rng.exponential(10, 400)])
    ev = np.ones(800, dtype=int)
    grp = np.array(["fast"] * 400 + ["slow"] * 400)
    assert logrank_test(dur, ev, grp).p_value < 1e-6


def test_input_validation():
    with pytest.raises(ValueError):
        kaplan_meier(np.array([1.0, 2.0]), np.array([1]))
    with pytest.raises(ValueError):
        logrank_test(np.array([1.0, 2.0]), np.array([1, 1]), np.array(["a", "a"]))
