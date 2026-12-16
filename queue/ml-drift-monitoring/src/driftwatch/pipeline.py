"""End-to-end simulation: train, profile, then monitor weekly batches as they would arrive.

Week ``w`` brings the new applications of week ``w`` (inputs + scores) and the labels of
week ``w - label_lag_weeks``. This is what makes drift monitoring valuable: input and
prediction drift are visible immediately, performance only weeks later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from driftwatch.config import MonitorConfig
from driftwatch.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, Scenario, generate_dataset
from driftwatch.model import train_model
from driftwatch.monitor import BatchReport, DriftMonitor, worst
from driftwatch.profile import ReferenceProfile, build_profile
from driftwatch.report import render_markdown


@dataclass
class SimulationResult:
    profile: ReferenceProfile
    reports: list[BatchReport]

    def first_week(self, predicate) -> int | None:
        for r in self.reports:
            if predicate(r):
                return int(r.meta["week"])
        return None

    def summary(self) -> dict[str, object]:
        def feature_first(name: str, level: str = "warn") -> int | None:
            return self.first_week(
                lambda r: any(f.name == name and f.severity in _at_least(level) for f in r.features)
            )

        return {
            "baseline_auc": round(self.profile.baseline["auc"], 4),
            "weeks": len(self.reports),
            "alert_weeks": [int(r.meta["week"]) for r in self.reports if r.severity == "alert"],
            "first_feature_warn": {n: feature_first(n) for n in [*self.profile.numeric, *self.profile.categorical]},
            "first_feature_alert": {
                n: feature_first(n, "alert") for n in [*self.profile.numeric, *self.profile.categorical]
            },
            "first_prediction_alert": self.first_week(
                lambda r: r.prediction is not None and r.prediction.severity == "alert"
            ),
            "first_performance_flag_report_week": self.first_week(
                lambda r: r.performance is not None and r.performance.severity != "ok"
            ),
            "first_performance_alert_report_week": self.first_week(
                lambda r: r.performance is not None and r.performance.severity == "alert"
            ),
        }


def _at_least(level: str) -> set[str]:
    return {"warn", "alert"} if level == "warn" else {"alert"}


def run_simulation(
    config: MonitorConfig | None = None, seed: int = 42, weeks: int = 12, n_reference: int = 20_000,
    n_per_week: int = 3_000, scenario: Scenario | None = None,
) -> SimulationResult:
    cfg = config or MonitorConfig()
    reference, batches = generate_dataset(n_reference, n_per_week, weeks, seed, scenario)
    model = train_model(reference, seed)
    profile = build_profile(
        reference, NUMERIC_FEATURES, CATEGORICAL_FEATURES, scores=model.holdout_scores,
        baseline={"auc": model.holdout_auc, "brier": model.holdout_brier},
        bins=cfg.psi.bins, sample_size=cfg.profile.ks_sample_size,
    )
    monitor = DriftMonitor(profile, cfg)
    lag = cfg.performance.label_lag_weeks

    scored: list[np.ndarray] = []
    reports: list[BatchReport] = []
    for week, batch in enumerate(batches, start=1):
        scores = model.predict_proba(batch)
        scored.append(scores)
        report = monitor.check(f"week_{week:02d}", batch.drop(columns=[TARGET]), scores)
        report.meta["week"] = week
        labelled_week = week - lag
        if labelled_week >= 1:
            lb = batches[labelled_week - 1]
            report.performance = monitor.check_performance(
                f"week_{labelled_week:02d}", lb[TARGET].to_numpy(), scored[labelled_week - 1]
            )
            report.severity = worst([report.severity, report.performance.severity])
        reports.append(report)
    return SimulationResult(profile=profile, reports=reports)


def false_alarm_study(
    config: MonitorConfig | None = None, n_seeds: int = 20, weeks: int = 12, n_per_week: int = 3_000,
) -> dict[str, float]:
    """Share of perfectly stable weeks that would raise at least one flag under different policies.

    Runs the stable scenario (no drift injected) for ``n_seeds`` seeds and re-applies three
    alerting rules to the same feature/prediction checks:

    * ``p_value_only``: any check with p < 0.05 (the naive "it's significant" approach)
    * ``psi_only``:     any check with PSI >= warn threshold
    * ``driftwatch``:   the configured policy (PSI threshold AND Bonferroni-adjusted test)
    """
    cfg = config or MonitorConfig()
    flagged = {"p_value_only": 0, "psi_only": 0, "driftwatch": 0}
    total = 0
    for seed in range(n_seeds):
        result = run_simulation(cfg, seed=1000 + seed, weeks=weeks, n_per_week=n_per_week,
                                scenario=Scenario.stable())
        for r in result.reports:
            checks = [*r.features, *([r.prediction] if r.prediction else [])]
            total += 1
            flagged["p_value_only"] += any(c.p_value < 0.05 for c in checks)
            flagged["psi_only"] += any(
                c.psi >= (cfg.prediction.psi_warn if c.kind == "prediction" else cfg.psi.warn) for c in checks
            )
            flagged["driftwatch"] += any(c.severity != "ok" for c in checks)
    return {"stable_weeks": total, **{k: round(v / total, 4) for k, v in flagged.items()}}


def write_outputs(result: SimulationResult, out_dir: str | Path) -> Path:
    """Write profile.json, one JSON per week, alerts.jsonl and a Markdown summary report."""
    out = Path(out_dir)
    (out / "batches").mkdir(parents=True, exist_ok=True)
    result.profile.to_json(out / "profile.json")
    with open(out / "alerts.jsonl", "w") as alerts:
        for r in result.reports:
            (out / "batches" / f"{r.batch_id}.json").write_text(json.dumps(r.to_dict(), indent=2))
            for f in r.flagged():
                alerts.write(json.dumps({"batch": r.batch_id, "check": f.name, "severity": f.severity,
                                         "psi": f.psi, "detail": f.detail}) + "\n")
            if r.performance and r.performance.severity != "ok":
                alerts.write(json.dumps({"batch": r.batch_id, "check": "performance",
                                         "labels_from": r.performance.batch_id,
                                         "severity": r.performance.severity,
                                         "detail": "; ".join(r.performance.reasons)}) + "\n")
    (out / "summary.json").write_text(json.dumps(result.summary(), indent=2))
    report_path = out / "drift_report.md"
    report_path.write_text(render_markdown(result.reports, result.profile))
    return report_path
