import json
from datetime import datetime, timedelta

import pytest
from conftest import ts

from pitfs.cli import main
from pitfs.data_gen import generate
from pitfs.offline_store import OfflineStore
from pitfs.pipeline import run_demo
from pitfs.registry import ALL_VIEWS
from pitfs.training import LABEL, build_label_df, leakage_experiment, weekly_cutoffs


def test_weekly_cutoffs():
    out = weekly_cutoffs(datetime(2025, 1, 1), datetime(2025, 1, 22))
    assert out == [datetime(2025, 1, d) for d in (1, 8, 15, 22)]


def test_labels(store):
    df = build_label_df(store, [ts(3), ts(6)], horizon_days=2, min_tenure_days=0, active_window_days=10)
    got = {(r.customer_id, r.event_ts.to_pydatetime()): r[LABEL] for _, r in df.iterrows()}
    # c1 @ day3: orders before (days 0, 2), none in days 3-5 window end 5 00:00 -> churned
    # c1 @ day6: orders before, none in days 6-7 -> churned
    # c2 @ day3: no orders before the cutoff -> not "active", excluded
    # c2 @ day6: ordered on day 4, nothing afterwards -> churned
    assert got == {(1, ts(3)): 1, (1, ts(6)): 1, (2, ts(6)): 1}
    df = build_label_df(store, [ts(3)], horizon_days=3, min_tenure_days=0, active_window_days=10)
    assert df[LABEL].tolist() == [0]  # c1 orders on day 5 18:00, within 3 days


@pytest.fixture(scope="module")
def small_sets():
    data = generate(n_customers=400, seed=11)
    s = OfflineStore()
    s.load_sources(data)
    for v in ALL_VIEWS:
        s.materialize(v)
    start = datetime(2025, 1, 1)
    labels = build_label_df(s, weekly_cutoffs(start + timedelta(days=120), start + timedelta(days=335)))
    sets = {
        "point_in_time": s.get_historical_features(labels, ALL_VIEWS),
        "same_day_join": s.get_same_day_features(labels, ALL_VIEWS),
    }
    yield sets, start + timedelta(days=280)
    s.close()


def test_leakage_experiment(small_sets):
    sets, split = small_sets
    res = leakage_experiment(sets, ALL_VIEWS, split)
    pit = res["strategies"]["point_in_time"]
    assert pit["offline"] == pit["production"]
    assert 0.5 < pit["offline"]["roc_auc"] <= 1.0
    assert res["sizes"]["train_rows"] > 0 and res["sizes"]["test_rows"] > 0


def test_leakage_experiment_rejects_misaligned_sets(small_sets):
    sets, split = small_sets
    bad = {**sets, "shuffled": sets["same_day_join"].sample(frac=1.0, random_state=0).reset_index(drop=True)}
    with pytest.raises(ValueError, match="shuffled"):
        leakage_experiment(bad, ALL_VIEWS, split)


def test_end_to_end_demo_and_cli(tmp_path, capsys):
    online_db = str(tmp_path / "online.sqlite")
    res = run_demo(tmp_path / "reports", str(tmp_path / "off.duckdb"), online_db, n_customers=300, seed=1)
    assert res["online"]["skew"]["mismatches"] == 0
    assert set(res["leakage_audit_rows_from_future"]["point_in_time"].values()) == {0}
    assert res["leakage_audit_rows_from_future"]["latest_snapshot"]["order_activity"] > 0
    assert json.loads((tmp_path / "reports" / "results.json").read_text())["dataset"]["customers"] == 300

    assert main(["get-online", "1", "2", "--online-db", online_db, "--now", "2026-01-01T00:00:00"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["entity_key"] for r in rows] == ["1", "2"]
    assert "order_activity__orders_7d" in rows[0]
