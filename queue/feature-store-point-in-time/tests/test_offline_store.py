import pandas as pd
import pytest
from conftest import ts

from pitfs.offline_store import audit_point_in_time
from pitfs.registry import ALL_VIEWS, CUSTOMER_PROFILE, ORDER_ACTIVITY, SUPPORT_ACTIVITY, get_view


def entities(*rows):
    return pd.DataFrame(rows, columns=["customer_id", "event_ts"]).astype({"event_ts": "datetime64[us]"})


def test_spine_covers_signup_to_end(store):
    counts = dict(store.con.execute("SELECT customer_id, count(*) FROM spine GROUP BY 1").fetchall())
    assert counts == {1: 10, 2: 7}


def test_snapshot_values(store):
    row = store.con.execute(
        "SELECT orders_7d, orders_30d, spend_30d, avg_basket_30d, days_since_last_order "
        "FROM fv_order_activity WHERE customer_id = 1 AND feature_ts = ?",
        [ts(3)],
    ).fetchall()[0]
    # snapshot of day 2 (end of day): orders on day 0 and day 2
    assert row == (2, 2, 30.0, 15.0, 0)


def test_materialize_is_idempotent(store):
    assert store.materialize(ORDER_ACTIVITY) == store.materialize(ORDER_ACTIVITY) == 17


def test_point_in_time_excludes_same_day_events(store):
    # Prediction at 00:00 on day 2 must not see the order placed at 12:00 on day 2.
    out = store.get_historical_features(entities((1, ts(2))), [ORDER_ACTIVITY])
    assert out.loc[0, "order_activity__orders_7d"] == 1
    assert out.loc[0, "order_activity__days_since_last_order"] == 1
    assert out.loc[0, "order_activity__feature_ts"] == pd.Timestamp(ts(2))


def test_same_day_join_leaks_future_events(store):
    out = store.get_same_day_features(entities((1, ts(2))), [ORDER_ACTIVITY])
    assert out.loc[0, "order_activity__orders_7d"] == 2
    assert out.loc[0, "order_activity__days_since_last_order"] == 0


def test_latest_join_ignores_event_time(store):
    out = store.get_latest_features(entities((1, ts(2))), [ORDER_ACTIVITY])
    assert out.loc[0, "order_activity__feature_ts"] == pd.Timestamp(ts(10))
    assert out.loc[0, "order_activity__orders_7d"] == 1  # window days 3-9 only holds the day-5 order


def test_boundary_is_inclusive_and_before_first_snapshot_is_null(store):
    out = store.get_historical_features(entities((2, ts(4)), (2, ts(3, 23))), [ORDER_ACTIVITY])
    assert out.loc[0, "order_activity__feature_ts"] == pd.Timestamp(ts(4))
    assert out.loc[0, "order_activity__orders_7d"] == 0
    assert pd.isna(out.loc[1, "order_activity__orders_7d"])


def test_ttl_drops_stale_snapshots(store):
    store.con.execute("DELETE FROM fv_order_activity WHERE feature_ts > ?", [ts(4)])
    store.con.execute("DELETE FROM fv_customer_profile WHERE feature_ts > ?", [ts(4)])
    out = store.get_historical_features(entities((1, ts(6)), (1, ts(9))), [ORDER_ACTIVITY, CUSTOMER_PROFILE])
    assert out.loc[0, "order_activity__orders_7d"] == 2  # 2 days old: still within TTL
    assert pd.isna(out.loc[1, "order_activity__orders_7d"])  # 5 days old: expired (TTL 2 days)
    assert out.loc[1, "customer_profile__tenure_days"] == 3  # 30-day TTL keeps it


def test_multiple_views_keep_row_order_and_extra_columns(store):
    df = entities((2, ts(9)), (1, ts(3)), (1, ts(9))).assign(label=[0, 1, 0])
    out = store.get_historical_features(df, list(ALL_VIEWS))
    assert out["customer_id"].tolist() == [2, 1, 1]
    assert out["label"].tolist() == [0, 1, 0]
    assert out["support_activity__tickets_7d"].tolist() == [0, 1, 0]  # day-1 ticket outside window at day 9
    assert out["customer_profile__tenure_days"].tolist() == [5, 2, 8]


def test_audit_counts_future_rows(store):
    df = entities((1, ts(2)), (1, ts(5)))
    assert audit_point_in_time(store.get_historical_features(df, [SUPPORT_ACTIVITY]), [SUPPORT_ACTIVITY]) == {
        "support_activity": 0
    }
    assert audit_point_in_time(store.get_latest_features(df, [SUPPORT_ACTIVITY]), [SUPPORT_ACTIVITY]) == {
        "support_activity": 2
    }


def test_get_view():
    assert get_view("order_activity") is ORDER_ACTIVITY
    with pytest.raises(KeyError):
        get_view("nope")
