import math

import pytest

from recsys.metrics import (
    average_precision_at_k,
    catalog_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_and_recall():
    recs = [1, 2, 3, 4]
    rel = {2, 4, 9}
    assert precision_at_k(recs, rel, 4) == 0.5
    assert precision_at_k(recs, rel, 2) == 0.5
    assert recall_at_k(recs, rel, 4) == pytest.approx(2 / 3)
    assert recall_at_k(recs, set(), 4) == 0.0


def test_precision_rejects_bad_k():
    with pytest.raises(ValueError):
        precision_at_k([1], {1}, 0)


def test_average_precision():
    # hits at ranks 1 and 3 -> (1/1 + 2/3) / min(2, 3)
    assert average_precision_at_k([5, 6, 7], {5, 7}, 3) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision_at_k([1, 2], {3}, 2) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k([1, 2, 3], {1, 2}, 3) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k([9, 1, 8], {1, 2}, 3) == pytest.approx(expected)
    assert ndcg_at_k([1], set(), 1) == 0.0


def test_catalog_coverage():
    assert catalog_coverage([[0, 1], [1, 2]], n_items=10) == 0.3
