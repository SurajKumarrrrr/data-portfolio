from conftest import ts

from pitfs.online_store import OnlineStore
from pitfs.pipeline import online_offline_skew
from pitfs.registry import ALL_VIEWS, ORDER_ACTIVITY


def test_online_matches_offline(store):
    online = OnlineStore()
    for v in ALL_VIEWS:
        online.materialize(store, v, ts(6))
    assert online.count() == 6
    skew = online_offline_skew(store, online, [1, 2], list(ALL_VIEWS), ts(6))
    assert skew == {"entities": 2, "values_compared": 16, "mismatches": 0}


def test_replaying_an_old_materialization_does_not_roll_back(store):
    online = OnlineStore()
    online.materialize(store, ORDER_ACTIVITY, ts(6))
    online.materialize(store, ORDER_ACTIVITY, ts(3))
    row = online.get_online_features([1], [ORDER_ACTIVITY], ts(6))[0]
    assert row["order_activity__feature_ts"] == ts(6)
    assert row["order_activity__orders_7d"] == 3


def test_ttl_missing_entity_and_future_snapshot_return_none(store):
    online = OnlineStore()
    online.materialize(store, ORDER_ACTIVITY, ts(6))
    stale, unknown = online.get_online_features([1, 99], [ORDER_ACTIVITY], ts(9))
    assert stale["order_activity__orders_30d"] is None
    assert unknown["order_activity__orders_30d"] is None
    early = online.get_online_features([1], [ORDER_ACTIVITY], ts(5))[0]
    assert early["order_activity__orders_30d"] is None  # snapshot is newer than "now"


def test_persists_to_disk(store, tmp_path):
    path = str(tmp_path / "online.sqlite")
    online = OnlineStore(path)
    online.materialize(store, ORDER_ACTIVITY, ts(6))
    online.close()
    reopened = OnlineStore(path)
    assert reopened.count(ORDER_ACTIVITY) == 2
    reopened.close()
