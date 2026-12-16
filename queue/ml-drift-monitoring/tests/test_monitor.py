import numpy as np
import pandas as pd
import pytest

from driftwatch.config import MonitorConfig, StatTestConfig
from driftwatch.monitor import DriftMonitor, classify, worst
from driftwatch.profile import build_profile


def _frame(n, seed, shift=0.0, p_b=0.3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "x": rng.normal(10 + shift, 2, n),
        "c": rng.choice(["a", "b"], n, p=[1 - p_b, p_b]),
    })


@pytest.fixture
def monitor():
    ref = _frame(20_000, 0)
    scores = np.random.default_rng(1).beta(2, 5, 5_000)
    prof = build_profile(ref, ["x"], ["c"], scores=scores, baseline={"auc": 0.80})
    return DriftMonitor(prof, MonitorConfig())


@pytest.mark.parametrize(
    ("psi", "p", "expected"),
    [
        (0.5, 0.5, "ok"),  # big PSI but not significant -> noise on a tiny batch
        (0.01, 1e-12, "ok"),  # significant but negligible effect -> large-n artefact
        (0.15, 1e-6, "warn"),
        (0.30, 1e-6, "alert"),
    ],
)
def test_classify_policy(psi, p, expected):
    assert classify(psi, p, warn=0.1, alert=0.25, alpha=0.01) == expected


def test_worst():
    assert worst(["ok", "alert", "warn"]) == "alert"
    assert worst([]) == "ok"


def test_bonferroni_alpha(monitor):
    # 2 features + prediction = 3 tests
    assert monitor.alpha_effective == pytest.approx(0.01 / 3)
    no_bonf = DriftMonitor(monitor.profile, MonitorConfig(tests=StatTestConfig(bonferroni=False)))
    assert no_bonf.alpha_effective == 0.01


def test_stable_batch_is_ok(monitor):
    scores = np.random.default_rng(2).beta(2, 5, 3_000)
    report = monitor.check("b1", _frame(3_000, 5), scores)
    assert report.severity == "ok"
    assert report.flagged() == []


def test_numeric_and_categorical_shift_detected(monitor):
    report = monitor.check("b2", _frame(3_000, 6, shift=2.0, p_b=0.7))
    sev = {f.name: f.severity for f in report.features}
    assert sev == {"x": "alert", "c": "alert"}
    assert report.prediction is None  # no scores passed
    assert "-> 70.0%" in report.features[1].detail


def test_prediction_drift(monitor):
    report = monitor.check("b3", _frame(3_000, 7), np.random.default_rng(3).beta(4, 4, 3_000))
    assert report.prediction is not None and report.prediction.severity == "alert"
    assert report.severity == "alert"


def test_unseen_category_reported(monitor):
    batch = _frame(3_000, 8)
    batch.loc[:500, "c"] = "brand_new"
    report = monitor.check("b4", batch)
    cat = report.features[1]
    assert "unseen categories: brand_new" in cat.detail
    assert cat.severity != "ok"


def test_missing_column_raises(monitor):
    with pytest.raises(KeyError):
        monitor.check("b5", _frame(100, 9).drop(columns=["c"]))


def test_performance_checks(monitor):
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 2_000)
    good_scores = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 2_000), 0, 1)
    ok = monitor.check_performance("w", y, np.clip(good_scores - (good_scores.mean() - y.mean()), 0, 1))
    assert ok.auc > 0.9 and ok.severity == "ok"

    random_scores = rng.random(2_000)
    bad = monitor.check_performance("w", y, random_scores)
    assert bad.severity == "alert"
    assert any("below floor" in r for r in bad.reasons)

    miscal = monitor.check_performance("w", y, np.clip(good_scores * 0.3, 0, 1))
    assert miscal.severity == "warn"
    assert any("calibration gap" in r for r in miscal.reasons)
