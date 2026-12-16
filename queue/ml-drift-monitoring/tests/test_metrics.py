import numpy as np
import pytest

from driftwatch.metrics import (
    OTHER,
    bin_proportions,
    category_proportions,
    chi2_test,
    ks_test,
    psi_categorical,
    psi_from_proportions,
    psi_numeric,
    quantile_edges,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_psi_of_identical_distribution_is_zero():
    p = np.array([0.2, 0.3, 0.5])
    assert psi_from_proportions(p, p) == pytest.approx(0.0)


def test_psi_is_symmetric_and_positive():
    a, b = np.array([0.1, 0.4, 0.5]), np.array([0.3, 0.3, 0.4])
    assert psi_from_proportions(a, b) == pytest.approx(psi_from_proportions(b, a))
    assert psi_from_proportions(a, b) > 0


def test_psi_handles_empty_bins():
    assert np.isfinite(psi_from_proportions(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5])))


def test_psi_numeric_small_for_same_distribution_large_for_shift(rng):
    ref = rng.normal(0, 1, 20_000)
    assert psi_numeric(ref, rng.normal(0, 1, 5_000)) < 0.02
    assert psi_numeric(ref, rng.normal(1, 1, 5_000)) > 0.25


def test_quantile_edges_dedupe_discrete_values():
    edges = quantile_edges(np.array([0, 0, 0, 0, 1, 1, 2]), bins=10)
    assert list(edges) == sorted(set(edges))
    assert len(edges) <= 3


def test_quantile_edges_reject_all_missing():
    with pytest.raises(ValueError):
        quantile_edges(np.array([np.nan, np.nan]))


def test_bin_proportions_cover_out_of_range_and_ignore_nan():
    props = bin_proportions(np.array([-100.0, 0.5, 100.0, np.nan]), np.array([0.0, 1.0]))
    assert props.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_unseen_categories_are_pooled_into_other():
    props = category_proportions(["a", "b", "new", "new", None], ["a", "b"])
    assert props == {"a": 0.25, "b": 0.25, OTHER: 0.5}


def test_psi_categorical_detects_mix_change():
    ref = {"a": 0.9, "b": 0.1}
    assert psi_categorical(ref, ref) == pytest.approx(0.0)
    assert psi_categorical(ref, {"a": 0.5, "b": 0.5}) > 0.25


def test_ks_test(rng):
    ref = rng.normal(0, 1, 2_000)
    _, p_same = ks_test(ref, rng.normal(0, 1, 2_000))
    stat, p_shift = ks_test(ref, rng.normal(0.5, 1, 2_000))
    assert p_same > 0.01
    assert p_shift < 1e-10 and stat > 0.1
    assert ks_test(ref, np.array([np.nan])) == (0.0, 1.0)


def test_chi2_test_same_vs_shifted():
    ref = {"a": 0.5, "b": 0.5, OTHER: 0.0}
    _, p_same = chi2_test(ref, 10_000, {"a": 500, "b": 500, OTHER: 0})
    _, p_shift = chi2_test(ref, 10_000, {"a": 700, "b": 300, OTHER: 0})
    assert p_same > 0.5
    assert p_shift < 1e-6


def test_chi2_test_empty_current_batch():
    assert chi2_test({"a": 1.0}, 100, {"a": 0}) == (0.0, 1.0)
