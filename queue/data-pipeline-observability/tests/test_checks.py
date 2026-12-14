from dataclasses import replace
from datetime import timedelta

import pytest

from conftest import T0, add_daily_runs
from pipeobs.checks import (
    check_duration,
    check_freshness,
    check_last_run,
    check_schedule,
    check_volume,
    robust_z,
    run_checks,
    volume_status,
)
from pipeobs.config import PipelineConfig, VolumeConfig
from pipeobs.models import RunStatus, Severity

DAY = timedelta(days=1)


def test_schedule_ok_and_missed(store, cfg):
    add_daily_runs(store, 10)
    assert check_schedule(store, cfg, T0 + 9 * DAY + timedelta(hours=3)).status is Severity.OK
    # Day 10 run never started: at 02:30 we are still inside the grace period ...
    assert check_schedule(store, cfg, T0 + 10 * DAY + timedelta(hours=2, minutes=30)).status is Severity.OK
    # ... at 03:00 the slot is missed.
    res = check_schedule(store, cfg, T0 + 10 * DAY + timedelta(hours=3))
    assert res.status is Severity.FAIL
    assert "02:00" in res.message


def test_schedule_skipped_without_config(store):
    assert check_schedule(store, PipelineConfig("x"), T0).status is Severity.SKIP


def test_last_run_reports_failure_and_ignores_running(store, cfg):
    store.record_run("orders", T0, T0 + timedelta(minutes=5), RunStatus.FAILED, error="boom")
    store.start_run("orders", T0 + timedelta(hours=1))
    res = check_last_run(store, cfg, T0 + timedelta(hours=2))
    assert res.status is Severity.FAIL and "boom" in res.message
    assert check_last_run(store, PipelineConfig("none"), T0).status is Severity.SKIP


@pytest.mark.parametrize(("age_h", "expected"), [(5, Severity.OK), (27, Severity.WARN), (31, Severity.FAIL)])
def test_freshness_thresholds(store, cfg, age_h, expected):
    store.record_run("orders", T0, T0 + timedelta(minutes=10), RunStatus.SUCCESS, rows_written=1)
    now = T0 + timedelta(minutes=10, hours=age_h)
    assert check_freshness(store, cfg, now).status is expected


def test_freshness_fails_when_never_loaded(store, cfg):
    assert check_freshness(store, cfg, T0).status is Severity.FAIL


def test_robust_z_resists_outliers_and_flat_history():
    history = [100, 101, 99, 100, 102, 98, 1000]  # one huge outlier in the baseline
    assert abs(robust_z(101, history)) < 1
    assert robust_z(150, history) > 10
    assert robust_z(100, [100, 100, 100]) == 0
    assert robust_z(110, [100, 100, 100]) > 3  # flat history uses a 1% scale floor


def test_volume_status_floor_and_static_method():
    history = [1000.0, 1001.0, 999.0, 1000.0, 1002.0]
    status, _, _ = volume_status(1050, history, VolumeConfig())  # huge z, but only +5%
    assert status is Severity.OK
    status, _, _ = volume_status(1050, history, VolumeConfig(min_rel_change=0.0))
    assert status is Severity.FAIL
    status, dev, _ = volume_status(500, history, VolumeConfig(method="static_pct"))
    assert status is Severity.FAIL and dev == pytest.approx(-0.5, abs=0.01)


def test_volume_check_detects_drop_and_respects_weekday(store, cfg):
    cfg = replace(cfg, volume=VolumeConfig(min_history=3))
    add_daily_runs(store, 28, rows=10_000)
    now = T0 + 27 * DAY + timedelta(hours=3)
    assert check_volume(store, cfg, now).status is Severity.OK
    started = T0 + 28 * DAY + timedelta(hours=2)
    store.record_run("orders", started, started + timedelta(minutes=10), RunStatus.SUCCESS, rows_written=3_000)
    res = check_volume(store, cfg, started + timedelta(hours=1))
    assert res.status is Severity.FAIL
    assert res.observed < -6


def test_volume_check_skips(store, cfg):
    assert check_volume(store, cfg, T0).status is Severity.SKIP
    add_daily_runs(store, 2)
    assert "comparable" in check_volume(store, cfg, T0 + DAY + timedelta(hours=3)).message
    assert check_volume(store, cfg, T0 + 5 * DAY).message == "no recent load to judge"


def test_duration_finished_and_stuck(store, cfg):
    add_daily_runs(store, 10, duration_min=10)
    slow = T0 + 10 * DAY + timedelta(hours=2)
    store.record_run("orders", slow, slow + timedelta(minutes=25), RunStatus.SUCCESS, rows_written=1000)
    assert check_duration(store, cfg, slow + timedelta(hours=1)).status is Severity.WARN

    stuck = T0 + 11 * DAY + timedelta(hours=2)
    store.start_run("orders", stuck)
    assert check_duration(store, cfg, stuck + timedelta(minutes=25)).status is Severity.OK  # running, not yet 3x
    res = check_duration(store, cfg, stuck + timedelta(minutes=35))
    assert res.status is Severity.FAIL and "running for" in res.message


def test_duration_skips_without_history(store, cfg):
    add_daily_runs(store, 2)
    assert check_duration(store, cfg, T0 + DAY + timedelta(hours=3)).status is Severity.SKIP
    assert check_duration(store, cfg, T0 + 10 * DAY).status is Severity.SKIP


def test_run_checks_covers_every_check(store, cfg):
    add_daily_runs(store, 10)
    results = run_checks(store, [cfg], T0 + 9 * DAY + timedelta(hours=3))
    assert {r.check for r in results} == {"schedule", "last_run", "freshness", "volume", "duration"}
    assert not any(r.status.is_alert for r in results)
