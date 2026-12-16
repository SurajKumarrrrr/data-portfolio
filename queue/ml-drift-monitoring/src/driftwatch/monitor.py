"""Batch drift checks against a ReferenceProfile, with a severity policy from MonitorConfig."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from driftwatch.config import MonitorConfig
from driftwatch.metrics import (
    bin_proportions,
    category_proportions,
    chi2_test,
    ks_test,
    psi_categorical,
    psi_from_proportions,
)
from driftwatch.profile import NumericProfile, ReferenceProfile

SEVERITY_ORDER = {"ok": 0, "warn": 1, "alert": 2}


def worst(severities: list[str]) -> str:
    return max(severities, key=SEVERITY_ORDER.__getitem__, default="ok")


@dataclass
class DriftResult:
    name: str
    kind: str  # numeric | categorical | prediction
    psi: float
    test: str  # ks | chi2
    statistic: float
    p_value: float
    severity: str
    detail: str
    missing_rate: float


@dataclass
class PerformanceResult:
    batch_id: str
    n_labelled: int
    auc: float
    brier: float
    observed_rate: float
    mean_score: float
    calibration_gap: float
    severity: str
    reasons: list[str]


@dataclass
class BatchReport:
    batch_id: str
    n_rows: int
    features: list[DriftResult]
    prediction: DriftResult | None = None
    performance: PerformanceResult | None = None
    severity: str = "ok"
    alpha_effective: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def flagged(self) -> list[DriftResult]:
        items = [*self.features, *([self.prediction] if self.prediction else [])]
        return [r for r in items if r.severity != "ok"]


def classify(psi: float, p_value: float, warn: float, alert: float, alpha: float) -> str:
    """PSI decides how bad a shift is; the test only confirms it is not sampling noise."""
    if p_value >= alpha:
        return "ok"
    if psi >= alert:
        return "alert"
    if psi >= warn:
        return "warn"
    return "ok"


class DriftMonitor:
    def __init__(self, profile: ReferenceProfile, config: MonitorConfig | None = None) -> None:
        self.profile = profile
        self.config = config or MonitorConfig()

    @property
    def alpha_effective(self) -> float:
        alpha = self.config.tests.alpha
        if self.config.tests.bonferroni:
            n_tests = len(self.profile.numeric) + len(self.profile.categorical)
            n_tests += 1 if self.profile.prediction else 0
            alpha /= max(n_tests, 1)
        return alpha

    # -- single checks -------------------------------------------------------------------
    def _numeric(self, name: str, ref: NumericProfile, values: np.ndarray, kind: str, warn: float,
                 alert: float) -> DriftResult:
        arr = np.asarray(values, dtype=float)
        edges = np.asarray(ref.edges)
        psi = psi_from_proportions(np.asarray(ref.proportions), bin_proportions(arr, edges))
        stat, p = ks_test(np.asarray(ref.sample), arr)
        present = arr[~np.isnan(arr)]
        cur_mean = float(present.mean()) if present.size else float("nan")
        rel = (cur_mean - ref.mean) / abs(ref.mean) if ref.mean else float("nan")
        return DriftResult(
            name=name, kind=kind, psi=round(psi, 4), test="ks", statistic=round(stat, 4), p_value=p,
            severity=classify(psi, p, warn, alert, self.alpha_effective),
            detail=f"mean {ref.mean:.3g} -> {cur_mean:.3g} ({rel:+.1%})",
            missing_rate=float(np.isnan(arr).mean()) if arr.size else 0.0,
        )

    def _categorical(self, name: str, values: pd.Series) -> DriftResult:
        ref = self.profile.categorical[name]
        present = values.dropna().astype(str)
        cur = category_proportions(present, ref.categories)
        counts = {k: int(round(v * len(present))) for k, v in cur.items()}
        psi = psi_categorical(ref.proportions, cur)
        stat, p = chi2_test(ref.proportions, ref.n, counts)
        top = max(cur, key=lambda k: abs(cur[k] - ref.proportions.get(k, 0.0)))
        detail = f"largest change: {top} {ref.proportions.get(top, 0.0):.1%} -> {cur[top]:.1%}"
        unseen = sorted(set(present.unique()) - set(ref.categories))
        if unseen:
            detail += f"; unseen categories: {', '.join(unseen)}"
        return DriftResult(
            name=name, kind="categorical", psi=round(psi, 4), test="chi2", statistic=round(stat, 2), p_value=p,
            severity=classify(psi, p, self.config.psi.warn, self.config.psi.alert, self.alpha_effective),
            detail=detail, missing_rate=float(values.isna().mean()),
        )

    def check_performance(self, batch_id: str, labels: np.ndarray, scores: np.ndarray) -> PerformanceResult:
        """Evaluate delayed labels against the scores the model produced at the time."""
        cfg = self.config.performance
        y, s = np.asarray(labels), np.asarray(scores, dtype=float)
        auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
        observed, mean_score = float(y.mean()), float(s.mean())
        gap = observed - mean_score
        reasons: list[str] = []
        severity = "ok"
        base_auc = self.profile.baseline.get("auc")
        if auc < cfg.min_auc:
            reasons.append(f"AUC {auc:.3f} below floor {cfg.min_auc:.2f}")
        if base_auc is not None and base_auc - auc > cfg.max_auc_drop:
            reasons.append(f"AUC dropped {base_auc - auc:.3f} vs baseline {base_auc:.3f}")
        if reasons:
            severity = "alert"
        if abs(gap) > cfg.max_calibration_gap:
            reasons.append(f"calibration gap {gap:+.3f} (observed {observed:.3f} vs predicted {mean_score:.3f})")
            severity = worst([severity, "warn"])
        return PerformanceResult(
            batch_id=batch_id, n_labelled=int(len(y)), auc=round(auc, 4), brier=round(float(brier_score_loss(y, s)), 4),
            observed_rate=round(observed, 4), mean_score=round(mean_score, 4), calibration_gap=round(gap, 4),
            severity=severity, reasons=reasons,
        )

    # -- full batch ------------------------------------------------------------------------
    def check(self, batch_id: str, batch: pd.DataFrame, scores: np.ndarray | None = None) -> BatchReport:
        """Run all feature checks plus prediction drift (if scores and a prediction profile exist)."""
        missing = [c for c in [*self.profile.numeric, *self.profile.categorical] if c not in batch.columns]
        if missing:
            raise KeyError(f"batch is missing monitored columns: {missing}")
        psi_cfg = self.config.psi
        results = [
            self._numeric(name, ref, batch[name].to_numpy(dtype=float), "numeric", psi_cfg.warn, psi_cfg.alert)
            for name, ref in self.profile.numeric.items()
        ]
        results += [self._categorical(name, batch[name]) for name in self.profile.categorical]
        prediction = None
        if scores is not None and self.profile.prediction is not None:
            pc = self.config.prediction
            prediction = self._numeric("prediction_score", self.profile.prediction, scores, "prediction",
                                       pc.psi_warn, pc.psi_alert)
        severities = [r.severity for r in results] + ([prediction.severity] if prediction else [])
        return BatchReport(
            batch_id=batch_id, n_rows=len(batch), features=results, prediction=prediction,
            severity=worst(severities), alpha_effective=self.alpha_effective,
        )
