"""Alert thresholds, loaded from a TOML file so the policy lives outside the code."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PsiConfig:
    warn: float = 0.10
    alert: float = 0.25
    bins: int = 10


@dataclass(frozen=True)
class StatTestConfig:
    alpha: float = 0.01
    bonferroni: bool = True


@dataclass(frozen=True)
class PredictionConfig:
    psi_warn: float = 0.10
    psi_alert: float = 0.20


@dataclass(frozen=True)
class PerformanceConfig:
    min_auc: float = 0.70
    max_auc_drop: float = 0.05
    max_calibration_gap: float = 0.03
    label_lag_weeks: int = 4


@dataclass(frozen=True)
class ProfileConfig:
    ks_sample_size: int = 2000


@dataclass(frozen=True)
class MonitorConfig:
    psi: PsiConfig = field(default_factory=PsiConfig)
    tests: StatTestConfig = field(default_factory=StatTestConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)

    def __post_init__(self) -> None:
        if not 0 < self.psi.warn < self.psi.alert:
            raise ValueError("psi thresholds must satisfy 0 < warn < alert")
        if not 0 < self.prediction.psi_warn < self.prediction.psi_alert:
            raise ValueError("prediction thresholds must satisfy 0 < psi_warn < psi_alert")
        if not 0 < self.tests.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if self.psi.bins < 2:
            raise ValueError("need at least 2 PSI bins")


def load_config(path: str | Path | None = None) -> MonitorConfig:
    """Load a MonitorConfig from TOML; missing sections fall back to defaults."""
    if path is None:
        return MonitorConfig()
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    return MonitorConfig(
        psi=PsiConfig(**raw.get("psi", {})),
        tests=StatTestConfig(**raw.get("tests", {})),
        prediction=PredictionConfig(**raw.get("prediction", {})),
        performance=PerformanceConfig(**raw.get("performance", {})),
        profile=ProfileConfig(**raw.get("profile", {})),
    )
