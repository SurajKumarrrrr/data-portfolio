import numpy as np
import pytest

from iot_anomaly.features import SeasonalBaseline, _slot


def test_slot_encoding(fleet):
    readings, _ = fleet
    slots = _slot(readings["timestamp"])
    assert slots.min() == 0
    assert slots.max() == 2 * 96 - 1


def test_transform_requires_fit(fleet):
    with pytest.raises(RuntimeError):
        SeasonalBaseline().transform(fleet[0])


def test_features_aligned_and_finite(split):
    train, test = split
    base = SeasonalBaseline().fit(train)
    x = base.transform(test)
    assert x.index.equals(test.index)
    assert x.shape[1] == 3 * 4
    assert np.isfinite(x.to_numpy()).all()


def test_residuals_remove_shift_pattern(split):
    """Seasonal residual should have far smaller spread than the raw signal."""
    train, test = split
    clean = test[~test["is_anomaly"]]
    resid = SeasonalBaseline().fit(train).residuals(clean)
    assert resid["temperature_c"].std() < 0.3 * clean["temperature_c"].std()


def test_resid_z_is_roughly_standard_on_clean_train(split):
    train, _ = split
    clean = train[~train["is_anomaly"]]
    x = SeasonalBaseline().fit(train).transform(clean)
    med = x["vibration_mm_s__resid_z"].median()
    assert abs(med) < 0.5


def test_stuck_sensor_has_very_low_rolling_std(fleet, split):
    readings, events = fleet
    train, test = split
    base = SeasonalBaseline().fit(train)
    x = base.transform(test)
    ev = events[(events["anomaly_type"] == "stuck") & (events["split"] == "test")].iloc[0]
    inside = (
        (test["machine_id"] == ev.machine_id)
        & test["timestamp"].between(ev.start + (ev.end - ev.start) / 2, ev.end)
    )
    assert (x.loc[inside, f"{ev.sensor}__rstd_log"] < -5).all()
