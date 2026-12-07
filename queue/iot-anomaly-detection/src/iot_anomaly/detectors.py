"""Three detectors with one interface: ``fit(train) -> score(df) -> predict(df)``.

* :class:`RollingZScoreDetector` - per-sensor z-score of the seasonal residual against a
  trailing window. Transparent, cheap, easy to explain to a shop-floor engineer.
* :class:`IsolationForestDetector` - multivariate Isolation Forest on engineered features
  (residual level, jumps, rolling volatility). Catches patterns a single threshold misses,
  e.g. a frozen sensor whose value is perfectly "normal".
* :class:`FlatlineDetector` - rule-based sensor-health check: a value that has not changed
  for ``min_run`` readings. Real analogue signals always carry some noise, so a perfectly
  flat line means a dead sensor or a frozen PLC tag.
* :class:`EnsembleDetector` - flags a reading if any member is above its threshold.

Scores are higher-is-more-anomalous. Thresholds are calibrated on the training window
only (a quantile of training scores), never on labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import SeasonalBaseline
from .generate import SENSORS


class Detector:
    """Base class; subclasses implement ``fit`` and ``score``."""

    name: str = "detector"
    threshold_: float

    def fit(self, train: pd.DataFrame) -> Detector:  # pragma: no cover - interface
        raise NotImplementedError

    def score(self, df: pd.DataFrame) -> pd.Series:  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> pd.Series:
        return self.score(df) >= self.threshold_


@dataclass
class RollingZScoreDetector(Detector):
    """Max absolute z-score across sensors versus a trailing window of residuals.

    The window is shifted by one reading so the current value never contributes to its own
    mean/std (no look-ahead, same behaviour as a streaming implementation).
    """

    window: int = 72  # 6 h at 5-minute sampling
    threshold: float = 5.0
    sensors: tuple[str, ...] = SENSORS
    name: str = "rolling_zscore"
    baseline_: SeasonalBaseline = field(default=None, init=False, repr=False)

    def fit(self, train: pd.DataFrame) -> RollingZScoreDetector:
        self.baseline_ = SeasonalBaseline(sensors=self.sensors).fit(train)
        self.threshold_ = self.threshold
        return self

    def per_sensor_z(self, df: pd.DataFrame) -> pd.DataFrame:
        """Absolute z-score per sensor (index aligned with ``df``)."""
        resid = self.baseline_.residuals(df)
        resid["machine_id"] = df["machine_id"].to_numpy()
        resid["_ts"] = df["timestamp"].to_numpy()
        resid = resid.sort_values(["machine_id", "_ts"])
        g = resid.groupby("machine_id")[list(self.sensors)]
        mean = g.transform(lambda s: s.shift(1).rolling(self.window, min_periods=12).mean())
        std = g.transform(lambda s: s.shift(1).rolling(self.window, min_periods=12).std())
        # floor the std so a very quiet window does not explode the score
        floor = std.groupby(resid["machine_id"]).transform("median") * 0.5
        z = (resid[list(self.sensors)] - mean).abs() / np.maximum(std, floor)
        return z.fillna(0.0).reindex(df.index)

    def score(self, df: pd.DataFrame) -> pd.Series:
        return self.per_sensor_z(df).max(axis=1).rename(self.name)


@dataclass
class IsolationForestDetector(Detector):
    """Isolation Forest on :class:`SeasonalBaseline` features.

    ``quantile`` sets the alert threshold as that quantile of the training scores, i.e. the
    expected false-positive rate on data that looks like the training window.
    """

    n_estimators: int = 200
    quantile: float = 0.995
    seed: int = 0
    name: str = "isolation_forest"
    baseline_: SeasonalBaseline = field(default=None, init=False, repr=False)
    model_: IsolationForest = field(default=None, init=False, repr=False)

    def fit(self, train: pd.DataFrame) -> IsolationForestDetector:
        self.baseline_ = SeasonalBaseline().fit(train)
        x = self.baseline_.transform(train)
        self.feature_names_ = list(x.columns)
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators, random_state=self.seed, n_jobs=-1
        ).fit(x.to_numpy())
        train_scores = -self.model_.score_samples(x.to_numpy())
        self.threshold_ = float(np.quantile(train_scores, self.quantile))
        return self

    def score(self, df: pd.DataFrame) -> pd.Series:
        x = self.baseline_.transform(df)
        return pd.Series(-self.model_.score_samples(x.to_numpy()), index=df.index, name=self.name)


@dataclass
class FlatlineDetector(Detector):
    """Score = length of the current run of identical values (max across sensors)."""

    min_run: int = 6  # 30 min at 5-minute sampling
    sensors: tuple[str, ...] = ("temperature_c", "vibration_mm_s", "pressure_bar")
    tolerance: float = 1e-9
    name: str = "flatline"

    def fit(self, train: pd.DataFrame) -> FlatlineDetector:
        self.threshold_ = float(self.min_run)
        return self

    @staticmethod
    def _run_length(changed: pd.Series) -> pd.Series:
        """1-based length of the current run of ``False`` values in ``changed``."""
        run_id = changed.cumsum()
        return changed.groupby(run_id).cumcount() + 1

    def score(self, df: pd.DataFrame) -> pd.Series:
        ordered = df.sort_values(["machine_id", "timestamp"])
        runs = []
        for s in self.sensors:
            diff = ordered.groupby("machine_id")[s].diff().abs()
            new_machine = ordered["machine_id"] != ordered["machine_id"].shift()
            changed = (diff > self.tolerance) | diff.isna() | new_machine
            runs.append(self._run_length(changed))
        out = pd.concat(runs, axis=1).max(axis=1).astype(float)
        return out.reindex(df.index).rename(self.name)


@dataclass
class EnsembleDetector(Detector):
    """OR-ensemble: score = max over members of score / member threshold, threshold = 1."""

    members: list[Detector] = field(default_factory=list)
    name: str = "ensemble"

    def fit(self, train: pd.DataFrame) -> EnsembleDetector:
        for m in self.members:
            m.fit(train)
        self.threshold_ = 1.0
        return self

    def score(self, df: pd.DataFrame) -> pd.Series:
        parts = [m.score(df) / m.threshold_ for m in self.members]
        return pd.concat(parts, axis=1).max(axis=1).rename(self.name)
