import numpy as np
import pandas as pd
import pytest

from recsys.data import SyntheticConfig, generate_interactions
from recsys.preprocess import (
    aggregate_events,
    build_matrix,
    confidence,
    filter_min_interactions,
    ground_truth,
    temporal_leave_last_out,
)


def _events() -> pd.DataFrame:
    ts = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"])
    return pd.DataFrame(
        {
            "user_id": [0, 0, 0, 0, 1],
            "item_id": [10, 10, 11, 12, 10],
            "event_type": ["view", "purchase", "view", "add_to_cart", "view"],
            "timestamp": ts,
        }
    )


def test_aggregate_sums_weights_and_keeps_last_ts():
    agg = aggregate_events(_events())
    row = agg[(agg.user_id == 0) & (agg.item_id == 10)].iloc[0]
    assert row.strength == 6.0  # view (1) + purchase (5)
    assert row.last_ts == pd.Timestamp("2026-01-02")
    assert len(agg) == 4


def test_aggregate_rejects_unknown_event():
    bad = _events().assign(event_type="click")
    with pytest.raises(ValueError, match="Unknown event types"):
        aggregate_events(bad)


def test_temporal_split_holds_out_most_recent():
    agg = aggregate_events(_events())
    train, test = temporal_leave_last_out(agg, n_test=1)
    assert set(test.item_id) == {12}  # user 0's latest item
    assert 1 in set(train.user_id)  # user 1 has only one item -> stays in train
    assert len(train) + len(test) == len(agg)
    assert ground_truth(test) == {0: {12}}


def test_temporal_split_no_future_leakage():
    events, _ = generate_interactions(SyntheticConfig(n_users=100, n_items=60, seed=1))
    train, test = temporal_leave_last_out(aggregate_events(events), n_test=3)
    last_train = train.groupby("user_id")["last_ts"].max()
    first_test = test.groupby("user_id")["last_ts"].min()
    assert (last_train.loc[first_test.index] <= first_test).all()
    assert test.groupby("user_id").size().eq(3).all()


def test_filter_min_interactions_is_k_core():
    events, _ = generate_interactions(SyntheticConfig(n_users=100, n_items=60, seed=2))
    agg = filter_min_interactions(aggregate_events(events), min_user=5, min_item=5)
    assert len(agg) > 0
    assert agg.groupby("user_id").size().min() >= 5
    assert agg.groupby("item_id").size().min() >= 5


def test_matrix_and_confidence():
    agg = aggregate_events(_events())
    m = build_matrix(agg, n_users=2, n_items=13)
    assert m.shape == (2, 13)
    assert m[0, 10] == 6.0
    c = confidence(m, alpha=10.0)
    assert c[0, 10] == pytest.approx(1 + 10 * np.log1p(6.0))
    assert c.nnz == m.nnz
    assert m[0, 10] == 6.0  # input not mutated


def test_generator_is_deterministic():
    a, _ = generate_interactions(SyntheticConfig(n_users=50, n_items=40, seed=7))
    b, _ = generate_interactions(SyntheticConfig(n_users=50, n_items=40, seed=7))
    pd.testing.assert_frame_equal(a, b)
    assert set(a.event_type) <= {"view", "add_to_cart", "purchase"}
