"""Tests that exercise the Dagster layer: definitions, partitioned runs, checks, schedules."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from dagster import AssetKey, DagsterInstance, build_schedule_context, materialize

from bikeflow import assets as bf
from bikeflow.definitions import daily_schedule, defs
from bikeflow.pipeline import backfill, run_partition, run_unpartitioned


@pytest.fixture()
def resource(tmp_path):
    return bf.DuckDBWarehouse(path=str(tmp_path / "wh.duckdb"))


def test_definitions_load():
    repo = defs.get_repository_def()
    keys = {k.to_user_string() for k in repo.asset_graph.get_all_asset_keys()}
    assert keys == {"stations", "raw_trips", "clean_trips", "daily_station_metrics",
                    "rebalancing_report"}
    assert defs.resolve_job_def("daily_trips_job").partitions_def == bf.daily_partitions
    check_names = {c.name for c in repo.asset_graph.asset_check_keys}
    assert check_names == {"quarantine_rate_below_threshold", "clean_trips_are_valid",
                           "net_flow_is_conserved"}


def test_partition_run_passes_all_checks(resource):
    instance = DagsterInstance.ephemeral()
    run_unpartitioned(["stations"], resource, instance)
    out = run_partition(date(2026, 6, 1), resource, instance)
    assert out == {"success": True, "checks_passed": 3, "checks_total": 3, "failed_checks": []}


def test_quarantine_check_fails_on_dirty_partition(resource, monkeypatch):
    """Raise the dirt rate above the 5% threshold and the ERROR check must fail."""
    from bikeflow import generate

    original = generate.generate_trips
    monkeypatch.setattr(
        bf, "generate_trips", lambda day, seed=42: original(day, seed=seed, dirty_rate=0.2)
    )
    instance = DagsterInstance.ephemeral()
    run_unpartitioned(["stations"], resource, instance)
    out = run_partition(date(2026, 6, 1), resource, instance)
    assert out["failed_checks"] == ["quarantine_rate_below_threshold"]


def test_materialize_records_metadata(resource):
    instance = DagsterInstance.ephemeral()
    run_unpartitioned(["stations"], resource, instance)
    result = materialize(
        [*bf.ALL_ASSETS, *bf.ALL_CHECKS],
        selection=[AssetKey("raw_trips")],
        partition_key="2026-06-02",
        resources={"warehouse_db": resource},
        instance=instance,
    )
    mats = result.asset_materializations_for_node("raw_trips")
    assert mats[0].partition == "2026-06-02"
    assert mats[0].metadata["rows"].value > 1000


def test_backfill_is_idempotent_and_conserves_flow(tmp_path):
    summary = backfill(date(2026, 6, 1), 2, str(tmp_path / "bf.duckdb"))
    assert summary["partitions_succeeded"] == 2
    assert summary["checks_passed"] == summary["checks_total"] == 6
    assert summary["idempotent_rerun"] == {"success": True, "counts_unchanged": True}
    counts = summary["table_counts"]
    assert counts["raw_trips"] == counts["clean_trips"] + counts["quarantine_trips"]
    assert counts["daily_station_metrics"] == 2 * counts["stations"]


def test_daily_schedule_targets_previous_day():
    tz = ZoneInfo("Europe/Berlin")
    ctx = build_schedule_context(scheduled_execution_time=datetime(2026, 6, 10, 2, 15, tzinfo=tz))
    schedule = defs.get_repository_def().get_schedule_def(daily_schedule.name)
    assert schedule.execution_timezone == "Europe/Berlin"
    run_requests = list(schedule.evaluate_tick(ctx).run_requests)
    assert run_requests[0].partition_key == "2026-06-09"
