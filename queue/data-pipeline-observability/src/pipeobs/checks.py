"""Health checks evaluated against the run metadata store at a point in time.

Five checks, each answering one operational question:

* ``schedule``  - did the run start when it should have?
* ``last_run``  - did the most recent run succeed?
* ``freshness`` - how old is the newest successfully loaded data?
* ``volume``    - is the row count of the latest load plausible vs. history?
* ``duration``  - is the latest (or currently running) run unusually slow?
"""

from __future__ import annotations

import statistics
from datetime import datetime, timedelta

from pipeobs.config import DurationConfig, PipelineConfig, VolumeConfig
from pipeobs.models import CheckResult, Run, RunStatus, Severity
from pipeobs.store import MetadataStore

MAD_TO_SIGMA = 0.6745


def _result(cfg: PipelineConfig, check: str, status: Severity, msg: str, now: datetime, **kw) -> CheckResult:
    return CheckResult(pipeline=cfg.name, check=check, status=status, message=msg, evaluated_at=now, **kw)


def check_schedule(store: MetadataStore, cfg: PipelineConfig, now: datetime) -> CheckResult:
    sched = cfg.schedule
    if sched is None:
        return _result(cfg, "schedule", Severity.SKIP, "no schedule configured", now)
    expected = now.replace(hour=sched.hour, minute=sched.minute, second=0, microsecond=0)
    # Use the most recent slot whose grace period has already elapsed.
    if expected + timedelta(minutes=sched.grace_minutes) > now:
        expected -= timedelta(days=1)
    window_start = expected - timedelta(minutes=sched.early_tolerance_minutes)
    latest = store.runs(cfg.name, now, limit=1)
    if latest and latest[0].started_at >= window_start:
        return _result(cfg, "schedule", Severity.OK, f"run started for slot {expected:%Y-%m-%d %H:%M}", now)
    return _result(
        cfg,
        "schedule",
        Severity.FAIL,
        f"no run started for slot {expected:%Y-%m-%d %H:%M} UTC (grace {sched.grace_minutes} min)",
        now,
        expected=expected.isoformat(),
    )


def check_last_run(store: MetadataStore, cfg: PipelineConfig, now: datetime) -> CheckResult:
    finished = [r for r in store.runs(cfg.name, now, limit=5) if r.status is not RunStatus.RUNNING]
    if not finished:
        return _result(cfg, "last_run", Severity.SKIP, "no finished runs yet", now)
    run = finished[0]
    if run.status is RunStatus.FAILED:
        return _result(cfg, "last_run", Severity.FAIL, f"last run failed: {run.error or 'unknown error'}", now)
    return _result(cfg, "last_run", Severity.OK, "last run succeeded", now)


def check_freshness(store: MetadataStore, cfg: PipelineConfig, now: datetime) -> CheckResult:
    last = store.last_success(cfg.name, now)
    if last is None or last.finished_at is None:
        return _result(cfg, "freshness", Severity.FAIL, "no successful load ever recorded", now)
    age_h = (now - last.finished_at).total_seconds() / 3600
    fc = cfg.freshness
    expected = f"< {fc.warn_after_hours:g}h"
    if age_h >= fc.fail_after_hours:
        status = Severity.FAIL
    elif age_h >= fc.warn_after_hours:
        status = Severity.WARN
    else:
        status = Severity.OK
    return _result(
        cfg, "freshness", status, f"data is {age_h:.1f}h old", now, observed=round(age_h, 2), expected=expected
    )


def robust_z(value: float, history: list[float]) -> float:
    """Median/MAD z-score; resistant to earlier anomalies polluting the baseline."""
    med = statistics.median(history)
    mad = statistics.median(abs(h - med) for h in history)
    if mad == 0:
        # Perfectly flat history: fall back to a 1%-of-median scale.
        mad = max(abs(med) * 0.01, 1.0)
    return MAD_TO_SIGMA * (value - med) / mad


def volume_status(value: float, history: list[float], vc: VolumeConfig) -> tuple[Severity, float, str]:
    """Pure scoring function (no I/O) so it can be unit-tested and ablated."""
    if vc.method == "static_pct":
        mean = statistics.fmean(history)
        dev = (value - mean) / mean if mean else 0.0
        status = Severity.FAIL if abs(dev) > vc.pct_threshold else Severity.OK
        return status, dev, f"{dev:+.1%} vs mean {mean:,.0f}"
    z = robust_z(value, history)
    med = statistics.median(history)
    rel = value / med - 1 if med else 0.0
    if abs(rel) < vc.min_rel_change:
        status = Severity.OK  # statistically unusual but not material
    elif abs(z) >= vc.z_fail:
        status = Severity.FAIL
    elif abs(z) >= vc.z_warn:
        status = Severity.WARN
    else:
        status = Severity.OK
    return status, z, f"robust z={z:+.1f}, {rel:+.1%} vs median {med:,.0f}"


def volume_history(latest: Run, previous: list[Run], vc: VolumeConfig) -> list[float]:
    runs = [r for r in previous if r.rows_written is not None]
    if vc.same_weekday:
        runs = [r for r in runs if r.started_at.weekday() == latest.started_at.weekday()]
    return [float(r.rows_written) for r in runs]  # type: ignore[arg-type]


def check_volume(store: MetadataStore, cfg: PipelineConfig, now: datetime) -> CheckResult:
    vc = cfg.volume
    successes = store.runs(cfg.name, now, limit=vc.lookback_runs + 1, status=RunStatus.SUCCESS)
    if not successes or successes[0].rows_written is None:
        return _result(cfg, "volume", Severity.SKIP, "no successful load with a row count", now)
    latest = successes[0]
    if (now - latest.finished_at).total_seconds() > vc.max_age_hours * 3600:  # type: ignore[operator]
        return _result(cfg, "volume", Severity.SKIP, "no recent load to judge", now)
    history = volume_history(latest, successes[1:], vc)
    if len(history) < vc.min_history:
        return _result(cfg, "volume", Severity.SKIP, f"only {len(history)} comparable loads", now)
    status, score, detail = volume_status(float(latest.rows_written), history, vc)  # type: ignore[arg-type]
    return _result(cfg, "volume", status, f"{latest.rows_written:,} rows ({detail})", now, observed=round(score, 3))


def _duration_baseline(previous: list[Run], dc: DurationConfig) -> float | None:
    durations = [r.duration_s for r in previous if r.status is RunStatus.SUCCESS and r.duration_s]
    durations = durations[: dc.lookback_runs]
    return statistics.median(durations) if len(durations) >= dc.min_history else None


def check_duration(store: MetadataStore, cfg: PipelineConfig, now: datetime) -> CheckResult:
    dc = cfg.duration
    runs = store.runs(cfg.name, now, limit=dc.lookback_runs * 2 + 1)
    if not runs or (now - runs[0].started_at).total_seconds() > dc.max_age_hours * 3600:
        return _result(cfg, "duration", Severity.SKIP, "no recent run", now)
    latest = runs[0]
    baseline = _duration_baseline(runs[1:], dc)
    if baseline is None:
        return _result(cfg, "duration", Severity.SKIP, "not enough history", now)
    running = latest.status is RunStatus.RUNNING
    elapsed = (now - latest.started_at).total_seconds() if running else latest.duration_s or 0.0
    ratio = elapsed / baseline
    if ratio >= dc.fail_factor:
        status = Severity.FAIL
    elif ratio >= dc.warn_factor and not running:
        status = Severity.WARN
    else:
        status = Severity.OK
    verb = "running for" if running else "took"
    return _result(
        cfg,
        "duration",
        status,
        f"{verb} {elapsed / 60:.1f} min ({ratio:.1f}x median {baseline / 60:.1f} min)",
        now,
        observed=round(ratio, 2),
        expected=f"< {dc.warn_factor:g}x median",
    )


ALL_CHECKS = (check_schedule, check_last_run, check_freshness, check_volume, check_duration)


def run_checks(store: MetadataStore, configs: list[PipelineConfig], now: datetime) -> list[CheckResult]:
    return [check(store, cfg, now) for cfg in configs for check in ALL_CHECKS]
