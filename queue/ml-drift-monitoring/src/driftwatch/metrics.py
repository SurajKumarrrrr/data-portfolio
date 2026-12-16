"""Drift statistics: Population Stability Index, Kolmogorov-Smirnov and chi-squared.

All functions are pure and work on plain numpy arrays / dicts so they are easy to test.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
from scipy import stats

EPS = 1e-4  # floor for empty bins so log(p/q) stays finite
OTHER = "__other__"


def quantile_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Inner bin edges from reference quantiles (duplicates removed for discrete data).

    Only the inner edges are returned; the outer bins are open (-inf, e1] and (ek, inf),
    so values outside the reference range still land in a bin. Bins are right-closed and
    edges are actual reference values ("lower" quantiles), which keeps discrete counts intact.
    """
    ref = np.asarray(reference, dtype=float)
    ref = ref[~np.isnan(ref)]
    if ref.size == 0:
        raise ValueError("reference contains no non-missing values")
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    return np.unique(np.quantile(ref, qs, method="lower"))


def bin_proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of non-missing values per bin defined by inner ``edges`` (len(edges) + 1 bins)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.zeros(len(edges) + 1)
    idx = np.searchsorted(edges, v, side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return counts / counts.sum()


def psi_from_proportions(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    """PSI = sum((a - e) * ln(a / e)). Symmetric, >= 0, 0 means identical distributions."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = quantile_edges(reference, bins)
    return psi_from_proportions(bin_proportions(reference, edges), bin_proportions(current, edges))


def category_proportions(values: Iterable[object], categories: list[str]) -> dict[str, float]:
    """Share per known category; anything unseen in the reference is pooled into ``__other__``."""
    known = set(categories)
    counts = dict.fromkeys([*categories, OTHER], 0)
    total = 0
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        key = str(v)
        counts[key if key in known else OTHER] += 1
        total += 1
    if total == 0:
        return dict.fromkeys(counts, 0.0)
    return {k: c / total for k, c in counts.items()}


def psi_categorical(expected: Mapping[str, float], actual: Mapping[str, float]) -> float:
    keys = sorted(set(expected) | set(actual))
    return psi_from_proportions(
        np.array([expected.get(k, 0.0) for k in keys]), np.array([actual.get(k, 0.0) for k in keys])
    )


def ks_test(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic and p-value (missing values dropped)."""
    r = np.asarray(reference, dtype=float)
    c = np.asarray(current, dtype=float)
    r, c = r[~np.isnan(r)], c[~np.isnan(c)]
    if r.size == 0 or c.size == 0:
        return 0.0, 1.0
    res = stats.ks_2samp(r, c)
    return float(res.statistic), float(res.pvalue)


def chi2_test(expected: Mapping[str, float], ref_n: int, actual_counts: Mapping[str, int]) -> tuple[float, float]:
    """Chi-squared test of homogeneity between reference shares (scaled by ``ref_n``) and current counts.

    Categories with zero count in both samples are dropped (they carry no information and
    would make the expected-frequency table degenerate).
    """
    keys = sorted(set(expected) | set(actual_counts))
    ref_counts = np.array([expected.get(k, 0.0) * ref_n for k in keys])
    cur_counts = np.array([float(actual_counts.get(k, 0)) for k in keys])
    keep = (ref_counts + cur_counts) > 0
    table = np.vstack([ref_counts[keep], cur_counts[keep]])
    if table.shape[1] < 2 or cur_counts.sum() == 0:
        return 0.0, 1.0
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    return float(chi2), float(p)
