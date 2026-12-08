"""Turn an event log into a weighted user-item matrix and a temporal train/test split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.data import EVENT_WEIGHTS


def aggregate_events(
    events: pd.DataFrame, weights: dict[str, float] = EVENT_WEIGHTS
) -> pd.DataFrame:
    """Sum event weights per (user, item); keep the last interaction time."""
    unknown = set(events["event_type"].unique()) - set(weights)
    if unknown:
        raise ValueError(f"Unknown event types: {sorted(unknown)}")
    df = events.assign(strength=events["event_type"].map(weights))
    return (
        df.groupby(["user_id", "item_id"], as_index=False)
        .agg(strength=("strength", "sum"), last_ts=("timestamp", "max"))
        .sort_values(["user_id", "last_ts"])
        .reset_index(drop=True)
    )


def filter_min_interactions(
    agg: pd.DataFrame, min_user: int = 5, min_item: int = 5, max_iter: int = 10
) -> pd.DataFrame:
    """Iteratively drop users and items with too few distinct interactions (k-core)."""
    for _ in range(max_iter):
        before = len(agg)
        item_counts = agg["item_id"].map(agg["item_id"].value_counts())
        agg = agg[item_counts >= min_item]
        user_counts = agg["user_id"].map(agg["user_id"].value_counts())
        agg = agg[user_counts >= min_user]
        if len(agg) == before:
            break
    return agg.reset_index(drop=True)


def temporal_leave_last_out(
    agg: pd.DataFrame, n_test: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's ``n_test`` most recent distinct items as the test set.

    Mirrors production: we train on the past and predict what the user touches next.
    Users with <= ``n_test`` items stay entirely in train.
    """
    agg = agg.sort_values(["user_id", "last_ts", "item_id"])
    rank_from_end = agg.groupby("user_id").cumcount(ascending=False)
    size = agg.groupby("user_id")["item_id"].transform("size")
    is_test = (rank_from_end < n_test) & (size > n_test)
    return agg[~is_test].reset_index(drop=True), agg[is_test].reset_index(drop=True)


def build_matrix(agg: pd.DataFrame, n_users: int, n_items: int) -> sp.csr_matrix:
    """CSR user x item matrix of raw interaction strengths."""
    return sp.csr_matrix(
        (agg["strength"].to_numpy(dtype=np.float64), (agg["user_id"], agg["item_id"])),
        shape=(n_users, n_items),
    )


def confidence(matrix: sp.csr_matrix, alpha: float = 40.0, eps: float = 1.0) -> sp.csr_matrix:
    """Hu, Koren & Volinsky (2008) log-scaled confidence: c = 1 + alpha * log(1 + r / eps)."""
    out = matrix.copy().astype(np.float64)
    out.data = 1.0 + alpha * np.log1p(out.data / eps)
    return out


def ground_truth(test: pd.DataFrame) -> dict[int, set[int]]:
    """Map user -> set of held-out items."""
    return {int(u): set(map(int, g)) for u, g in test.groupby("user_id")["item_id"]}
