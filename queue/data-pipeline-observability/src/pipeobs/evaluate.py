"""Replay checks over recorded history and score them against labelled incidents."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from pipeobs.alerting import AlertManager, RecordingNotifier
from pipeobs.checks import run_checks, volume_history, volume_status
from pipeobs.config import PipelineConfig, VolumeConfig
from pipeobs.models import CheckResult, RunStatus, Severity
from pipeobs.simulate import Incident, SimulationResult
from pipeobs.store import MetadataStore

ATTRIBUTION_WINDOW = timedelta(hours=30)


@dataclass
class ReplayLog:
    results: list[CheckResult] = field(default_factory=list)
    fired: list[CheckResult] = field(default_factory=list)
    resolved: list[CheckResult] = field(default_factory=list)
    suppressed: int = 0


def replay(
    store: MetadataStore,
    configs: list[PipelineConfig],
    start: datetime,
    end: datetime,
    step: timedelta = timedelta(hours=1),
    cooldown: timedelta = timedelta(hours=24),
) -> ReplayLog:
    """Run all checks every ``step`` between ``start`` and ``end`` like a cron job would."""
    manager = AlertManager(store, RecordingNotifier(), cooldown=cooldown)
    log = ReplayLog()
    now = start
    while now <= end:
        results = run_checks(store, configs, now)
        outcome = manager.process(results, now)
        log.results.extend(results)
        log.fired.extend(outcome.fired)
        log.resolved.extend(outcome.resolved)
        log.suppressed += len(outcome.suppressed)
        now += step
    return log


def _matches(inc: Incident, res: CheckResult) -> bool:
    return (
        res.pipeline == inc.pipeline and inc.scheduled_at <= res.evaluated_at <= inc.scheduled_at + ATTRIBUTION_WINDOW
    )


def score_incidents(log: ReplayLog, incidents: list[Incident]) -> dict[str, Any]:
    alerts = [r for r in log.results if r.status.is_alert]
    per_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inc in incidents:
        hits = [r for r in alerts if _matches(inc, r)]
        first = min(hits, key=lambda r: r.evaluated_at) if hits else None
        per_kind[inc.kind].append(
            {
                "detected": first is not None,
                "ttd_h": None if first is None else (first.evaluated_at - inc.scheduled_at).total_seconds() / 3600,
                "first_check": None if first is None else first.check,
            }
        )
    kinds = {}
    for kind, rows in sorted(per_kind.items()):
        ttds = [r["ttd_h"] for r in rows if r["ttd_h"] is not None]
        kinds[kind] = {
            "incidents": len(rows),
            "detected": sum(r["detected"] for r in rows),
            "median_ttd_h": round(statistics.median(ttds), 2) if ttds else None,
            "first_check": dict(Counter(r["first_check"] for r in rows if r["first_check"])),
        }
    attributed = [f for f in log.fired if any(_matches(i, f) for i in incidents)]
    all_ttd = [r["ttd_h"] for rows in per_kind.values() for r in rows if r["ttd_h"] is not None]
    alert_results = len(alerts)
    return {
        "incidents": len(incidents),
        "detected": sum(k["detected"] for k in kinds.values()),
        "median_ttd_h": round(statistics.median(all_ttd), 2) if all_ttd else None,
        "by_kind": kinds,
        "notifications_fired": len(log.fired),
        "notifications_attributed": len(attributed),
        "false_notifications": len(log.fired) - len(attributed),
        "alert_precision": round(len(attributed) / len(log.fired), 3) if log.fired else None,
        "notifications_resolved": len(log.resolved),
        "non_ok_check_results": alert_results,
        "suppressed_by_dedup": log.suppressed,
        "noise_reduction": round(1 - len(log.fired) / alert_results, 3) if alert_results else None,
        "check_evaluations": len(log.results),
    }


def volume_ablation(
    store: MetadataStore,
    configs: list[PipelineConfig],
    sim: SimulationResult,
    variants: dict[str, VolumeConfig] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score volume-scoring variants run-by-run (one decision per successful load)."""
    variants = variants or {
        "robust_z + same weekday + 15% floor (default)": VolumeConfig(),
        "robust_z + same weekday, no floor": VolumeConfig(min_rel_change=0.0),
        "robust_z + 15% floor, all days": VolumeConfig(same_weekday=False, lookback_runs=28),
        "static ±30% vs mean, all days": VolumeConfig(method="static_pct", same_weekday=False, lookback_runs=28),
    }
    labels = {(i.pipeline, i.day) for i in sim.incidents if i.kind.startswith("volume")}
    warmup_end = sim.start + timedelta(days=sim.warmup_days)
    out: dict[str, dict[str, Any]] = {}
    for name, vc in variants.items():
        tp = fp = fn = tn = 0
        for cfg in configs:
            cfg_v = replace(cfg, volume=vc)
            runs = store.runs(cfg_v.name, sim.end + timedelta(days=1), limit=10_000, status=RunStatus.SUCCESS)
            for idx, run in enumerate(runs):
                if run.started_at < warmup_end:
                    continue
                history = volume_history(run, runs[idx + 1 : idx + 1 + vc.lookback_runs], vc)
                if len(history) < vc.min_history:
                    continue
                status, _, _ = volume_status(float(run.rows_written or 0), history, vc)
                is_incident = (cfg.name, (run.started_at - sim.start).days) in labels
                flagged = status.is_alert
                tp += flagged and is_incident
                fp += flagged and not is_incident
                fn += (not flagged) and is_incident
                tn += (not flagged) and not is_incident
        out[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        }
    return out


def snapshot(results: list[CheckResult]) -> dict[str, dict[str, str]]:
    """pipeline -> check -> status, for the final health table."""
    table: dict[str, dict[str, str]] = defaultdict(dict)
    for r in results:
        table[r.pipeline][r.check] = r.status.value
    return dict(table)


def worst(results: list[CheckResult]) -> Severity:
    order = [Severity.FAIL, Severity.WARN, Severity.OK, Severity.SKIP]
    present = {r.status for r in results}
    return next((s for s in order if s in present), Severity.SKIP)
