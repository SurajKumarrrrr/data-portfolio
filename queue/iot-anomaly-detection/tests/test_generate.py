import pandas as pd

from iot_anomaly.generate import ANOMALY_TYPES, SENSORS, FleetConfig, generate_fleet


def test_shape_and_columns(fleet, small_cfg):
    readings, events = fleet
    assert len(readings) == small_cfg.n_machines * small_cfg.days * small_cfg.points_per_day
    assert set(SENSORS) <= set(readings.columns)
    assert readings["machine_id"].nunique() == small_cfg.n_machines
    assert len(events) == small_cfg.n_machines * (
        small_cfg.train_events_per_machine + small_cfg.test_events_per_machine
    )


def test_deterministic_with_seed():
    cfg = FleetConfig(n_machines=2, days=9, train_days=4, seed=3)
    a, ea = generate_fleet(cfg)
    b, eb = generate_fleet(cfg)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ea, eb)


def test_different_seed_changes_data():
    a, _ = generate_fleet(FleetConfig(n_machines=2, days=9, train_days=4, seed=1))
    b, _ = generate_fleet(FleetConfig(n_machines=2, days=9, train_days=4, seed=2))
    assert not a["temperature_c"].equals(b["temperature_c"])


def test_labels_match_event_table(fleet):
    readings, events = fleet
    for ev in events.itertuples():
        window = readings[
            (readings["machine_id"] == ev.machine_id)
            & readings["timestamp"].between(ev.start, ev.end)
        ]
        assert (window["anomaly_type"] == ev.anomaly_type).all()
    assert readings["is_anomaly"].sum() == (readings["anomaly_type"] != "").sum()


def test_all_types_present_in_test_split(fleet):
    _, events = fleet
    assert set(events.loc[events["split"] == "test", "anomaly_type"]) == set(ANOMALY_TYPES)


def test_events_do_not_overlap_per_machine(fleet):
    _, events = fleet
    for _, g in events.sort_values("start").groupby("machine_id"):
        assert (g["start"].iloc[1:].to_numpy() > g["end"].iloc[:-1].to_numpy()).all()


def test_stuck_sensor_is_constant(fleet):
    readings, events = fleet
    for ev in events[events["anomaly_type"] == "stuck"].itertuples():
        vals = readings.loc[
            (readings["machine_id"] == ev.machine_id)
            & readings["timestamp"].between(ev.start, ev.end),
            ev.sensor,
        ]
        assert vals.nunique() == 1


def test_production_schedule_visible(fleet):
    readings, _ = fleet
    clean = readings[~readings["is_anomaly"]]
    weekday = clean["timestamp"].dt.dayofweek < 5
    day = clean[weekday & clean["timestamp"].dt.hour.between(8, 20)]["spindle_rpm"].mean()
    night = clean[weekday & clean["timestamp"].dt.hour.isin([0, 1, 2, 3])]["spindle_rpm"].mean()
    assert day > 2 * night
