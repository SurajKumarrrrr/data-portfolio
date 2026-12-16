from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driftwatch.config import MonitorConfig, PsiConfig, load_config
from driftwatch.profile import ReferenceProfile, build_profile

CONFIG = Path(__file__).resolve().parents[1] / "config" / "thresholds.toml"


def _frame(n=5_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 2, n)
    x[:50] = np.nan
    return pd.DataFrame({"x": x, "c": rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1])})


def test_profile_contents():
    prof = build_profile(_frame(), ["x"], ["c"], scores=np.linspace(0, 1, 100), baseline={"auc": 0.8},
                         bins=10, sample_size=500)
    num = prof.numeric["x"]
    assert len(num.edges) == 9 and len(num.proportions) == 10
    assert sum(num.proportions) == pytest.approx(1.0)
    assert len(num.sample) == 500
    assert num.missing_rate == pytest.approx(0.01)
    assert prof.categorical["c"].categories == ["a", "b", "c"]
    assert prof.prediction is not None and prof.baseline["auc"] == 0.8


def test_profile_json_roundtrip(tmp_path):
    prof = build_profile(_frame(), ["x"], ["c"], scores=np.linspace(0, 1, 100), baseline={"auc": 0.8})
    prof.to_json(tmp_path / "p.json")
    loaded = ReferenceProfile.from_json(tmp_path / "p.json")
    assert loaded == prof


def test_profile_sampling_is_deterministic():
    a = build_profile(_frame(), ["x"], [], sample_size=100)
    b = build_profile(_frame(), ["x"], [], sample_size=100)
    assert a.numeric["x"].sample == b.numeric["x"].sample


def test_load_config_from_toml():
    cfg = load_config(CONFIG)
    assert cfg.psi.alert == 0.25
    assert cfg.performance.label_lag_weeks == 4
    assert load_config(None) == MonitorConfig()


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        MonitorConfig(psi=PsiConfig(warn=0.3, alert=0.2))
