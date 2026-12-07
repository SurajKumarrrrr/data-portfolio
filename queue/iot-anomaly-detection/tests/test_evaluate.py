import numpy as np
import pandas as pd
import pytest

from iot_anomaly.evaluate import event_metrics, group_alerts, point_metrics, recall_by_type

T0 = pd.Timestamp("2026-03-10")


def _ts(minutes: int) -> pd.Timestamp:
    return T0 + pd.Timedelta(minutes=minutes)


def test_point_metrics_perfect():
    y = pd.Series([0, 0, 1, 1])
    m = point_metrics(y, y.astype(bool), y.astype(float))
    assert m["point_f1"] == 1.0 and m["pr_auc"] == 1.0


def test_group_alerts_merges_close_flags_and_splits_machines():
    df = pd.DataFrame(
        {
            "machine_id": ["M01"] * 6 + ["M02"] * 2,
            "timestamp": [_ts(m) for m in (0, 5, 10, 60, 65, 200, 0, 5)],
        }
    )
    flags = pd.Series([True, True, False, True, True, False, True, True])
    alerts = group_alerts(df, flags, pd.Timedelta(minutes=15))
    assert len(alerts) == 3
    assert alerts["n_readings"].tolist() == [2, 2, 2]


def test_group_alerts_empty():
    df = pd.DataFrame({"machine_id": ["M01"], "timestamp": [T0]})
    assert group_alerts(df, pd.Series([False]), pd.Timedelta(minutes=5)).empty


def test_event_metrics_delay_and_false_alarms():
    events = pd.DataFrame(
        {
            "machine_id": ["M01", "M01"],
            "anomaly_type": ["drift", "spike"],
            "start": [_ts(0), _ts(500)],
            "end": [_ts(120), _ts(505)],
        }
    )
    alerts = pd.DataFrame(
        {
            "machine_id": ["M01", "M01", "M02"],
            "start": [_ts(30), _ts(300), _ts(10)],
            "end": [_ts(45), _ts(310), _ts(20)],
        }
    )
    summary, per_event = event_metrics(events, alerts, machine_days=2)
    assert summary["event_recall"] == 0.5
    assert summary["median_delay_min"] == 30
    assert summary["false_alerts"] == 2
    assert summary["false_alerts_per_machine_day"] == 1.0
    assert summary["alert_precision"] == pytest.approx(1 / 3)
    assert recall_by_type(per_event).to_dict() == {"drift": 1.0, "spike": 0.0}
    assert np.isnan(per_event.loc[1, "delay_min"])


def test_alert_starting_before_event_has_zero_delay():
    events = pd.DataFrame(
        {"machine_id": ["M01"], "anomaly_type": ["stuck"], "start": [_ts(60)], "end": [_ts(90)]}
    )
    alerts = pd.DataFrame({"machine_id": ["M01"], "start": [_ts(50)], "end": [_ts(70)]})
    summary, _ = event_metrics(events, alerts, machine_days=1)
    assert summary["median_delay_min"] == 0
