import numpy as np
import pandas as pd
import pytest

from iot_anomaly.detectors import (
    EnsembleDetector,
    FlatlineDetector,
    IsolationForestDetector,
    RollingZScoreDetector,
)


def _toy(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-03-02", periods=n, freq="5min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "machine_id": "M01",
            "temperature_c": 40 + rng.normal(0, 0.3, n),
            "vibration_mm_s": 2 + rng.normal(0, 0.1, n),
            "pressure_bar": 6 + rng.normal(0, 0.05, n),
            "spindle_rpm": 5000 + rng.normal(0, 20, n),
        }
    )


def test_zscore_flags_injected_spike():
    df = _toy()
    det = RollingZScoreDetector(window=48).fit(df)
    spiked = df.copy()
    spiked.loc[300, "vibration_mm_s"] += 3
    flags = det.predict(spiked)
    assert flags.loc[300]
    assert flags.drop(300).mean() < 0.01


def test_zscore_has_no_lookahead():
    """Changing a future value must not change past scores."""
    df = _toy()
    det = RollingZScoreDetector(window=48).fit(df)
    base = det.score(df)
    changed = df.copy()
    changed.loc[350:, "temperature_c"] += 10
    after = det.score(changed)
    pd.testing.assert_series_equal(base.loc[:349], after.loc[:349])


def test_flatline_run_length():
    changed = pd.Series([True, False, False, True, False])
    assert FlatlineDetector._run_length(changed).tolist() == [1, 2, 3, 1, 2]


def test_flatline_detects_frozen_sensor_only_after_min_run():
    df = _toy()
    df.loc[100:120, "pressure_bar"] = df.loc[99, "pressure_bar"]
    det = FlatlineDetector(min_run=6).fit(df)
    flags = det.predict(df)
    assert not flags.loc[:103].any()  # run length 5 at index 103 (99..103)
    assert flags.loc[104:120].all()
    assert not flags.loc[122:].any()


def test_flatline_resets_between_machines():
    a = _toy(20)
    b = _toy(20, seed=1).assign(machine_id="M02")
    b["temperature_c"] = a["temperature_c"].iloc[-1]  # same constant value as a's last reading
    df = pd.concat([a, b], ignore_index=True)
    score = FlatlineDetector().fit(df).score(df)
    assert score.iloc[20] == 1
    assert score.iloc[-1] == 20


def test_isolation_forest_threshold_matches_quantile(split):
    train, _ = split
    det = IsolationForestDetector(n_estimators=50, quantile=0.99).fit(train)
    rate = det.predict(train).mean()
    assert rate == pytest.approx(0.01, abs=0.003)


def test_ensemble_is_union_of_members(split):
    train, test = split
    z = RollingZScoreDetector()
    f = FlatlineDetector()
    ens = EnsembleDetector(members=[z, f]).fit(train)
    expected = z.predict(test) | f.predict(test)
    pd.testing.assert_series_equal(ens.predict(test), expected, check_names=False)
