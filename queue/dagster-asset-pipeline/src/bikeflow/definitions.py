"""Dagster code location: assets, checks, jobs, schedules and resources.

Load in the UI with:  dagster dev -m bikeflow.definitions
"""

from __future__ import annotations

import os

from dagster import (
    AssetSelection,
    Definitions,
    ScheduleDefinition,
    build_schedule_from_partitioned_job,
    define_asset_job,
)

from bikeflow.assets import (
    ALL_ASSETS,
    ALL_CHECKS,
    PARTITIONED_KEYS,
    DuckDBWarehouse,
)

daily_trips_job = define_asset_job(
    name="daily_trips_job",
    selection=AssetSelection.assets(*PARTITIONED_KEYS),
    description="Ingest, clean and aggregate one day of trips (plus their asset checks).",
)

refresh_job = define_asset_job(
    name="refresh_dimensions_and_report_job",
    selection=AssetSelection.assets("stations", "rebalancing_report"),
    description="Refresh the station dimension and rebuild the cross-day rebalancing report.",
)

# Runs at 02:15 Berlin time for the previous (complete) day's partition.
daily_schedule = build_schedule_from_partitioned_job(
    daily_trips_job, hour_of_day=2, minute_of_hour=15
)

weekly_report_schedule = ScheduleDefinition(
    job=refresh_job,
    cron_schedule="0 6 * * 1",
    execution_timezone="Europe/Berlin",
)

defs = Definitions(
    assets=ALL_ASSETS,
    asset_checks=ALL_CHECKS,
    jobs=[daily_trips_job, refresh_job],
    schedules=[daily_schedule, weekly_report_schedule],
    resources={
        "warehouse_db": DuckDBWarehouse(
            path=os.getenv("BIKEFLOW_DB", "artifacts/bikeflow.duckdb"),
        )
    },
)
