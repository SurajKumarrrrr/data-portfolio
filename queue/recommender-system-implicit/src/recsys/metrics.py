"""Top-k ranking metrics for a single user, plus catalogue coverage."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def average_precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """AP@k normalised by min(|relevant|, k)."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / min(len(relevant), k)


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Binary-relevance NDCG@k."""
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, item in enumerate(recommended[:k], start=1)
        if item in relevant
    )
    ideal = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return float(dcg / ideal)


def catalog_coverage(all_recommendations: Iterable[Sequence[int]], n_items: int) -> float:
    """Share of the catalogue that appears in at least one user's list."""
    seen: set[int] = set()
    for recs in all_recommendations:
        seen.update(int(i) for i in recs)
    return len(seen) / n_items
