"""Dagster software-defined assets and asset checks for the bike-sharing pipeline."""

from contextlib import contextmanager
from datetime import date
from pathlib import Path

import duckdb
from dagster import (
    AssetCheckExecutionContext,
    AssetCheckResult,
    AssetCheckSeverity,
    AssetExecutionContext,
    AssetKey,
    ConfigurableResource,
    DailyPartitionsDefinition,
    MaterializeResult,
    MetadataValue,
    asset,
    asset_check,
)

from bikeflow import warehouse
from bikeflow.generate import generate_trips, stations_frame

PARTITION_START = "2026-01-01"
daily_partitions = DailyPartitionsDefinition(start_date=PARTITION_START, timezone="Europe/Berlin")

MAX_QUARANTINE_RATE = 0.05


class DuckDBWarehouse(ConfigurableResource):
    """Connection factory for the local DuckDB file (swap for MotherDuck/Postgres in prod)."""

    path: str = "artifacts/bikeflow.duckdb"
    seed: int = 42

    @contextmanager
    def connect(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(self.path)
        try:
            yield con
        finally:
            con.close()


def _day(context: AssetExecutionContext) -> date:
    return date.fromisoformat(context.partition_key)


@asset(group_name="ingest", description="Station dimension (full refresh).")
def stations(warehouse_db: DuckDBWarehouse) -> MaterializeResult:
    with warehouse_db.connect() as con:
        n = warehouse.load_stations(con, stations_frame())
    return MaterializeResult(metadata={"rows": n})


@asset(
    group_name="ingest",
    partitions_def=daily_partitions,
    deps=[stations],
    description="One day of trips exactly as delivered by the source system.",
)
def raw_trips(context: AssetExecutionContext, warehouse_db: DuckDBWarehouse) -> MaterializeResult:
    day = _day(context)
    trips = generate_trips(day, seed=warehouse_db.seed)
    with warehouse_db.connect() as con:
        n = warehouse.load_raw_trips(con, day, trips)
    context.log.info("Loaded %s raw trips for %s", n, day)
    return MaterializeResult(metadata={"rows": n, "partition": str(day)})


@asset(
    group_name="transform",
    partitions_def=daily_partitions,
    deps=[raw_trips],
    description="Validated, de-duplicated trips; rejected rows go to quarantine_trips.",
)
def clean_trips(context: AssetExecutionContext, warehouse_db: DuckDBWarehouse) -> MaterializeResult:
    day = _day(context)
    with warehouse_db.connect() as con:
        stats = warehouse.clean_trips(con, day)
    total = stats["clean"] + stats["quarantined"]
    rate = stats["quarantined"] / total if total else 0.0
    return MaterializeResult(
        metadata={
            **{k: int(v) for k, v in stats.items()},
            "quarantine_rate": MetadataValue.float(round(rate, 4)),
        }
    )


@asset(
    group_name="marts",
    partitions_def=daily_partitions,
    deps=[clean_trips],
    description="Departures, arrivals and net flow per station and day.",
)
def daily_station_metrics(
    context: AssetExecutionContext, warehouse_db: DuckDBWarehouse
) -> MaterializeResult:
    with warehouse_db.connect() as con:
        n = warehouse.build_daily_station_metrics(con, _day(context))
    return MaterializeResult(metadata={"rows": n})


@asset(
    group_name="marts",
    deps=[daily_station_metrics],
    description="Stations with persistent imbalance across all loaded days (ops hand-off).",
)
def rebalancing_report(warehouse_db: DuckDBWarehouse) -> MaterializeResult:
    with warehouse_db.connect() as con:
        df = warehouse.rebalancing_report(con)
    out = Path(warehouse_db.path).parent / "rebalancing_report.csv"
    df.to_csv(out, index=False)
    return MaterializeResult(
        metadata={
            "rows": len(df),
            "path": str(out),
            "top_stations": MetadataValue.json(
                df.head(5)[["station_name", "avg_net_flow"]].to_dict("records")
            ),
        }
    )


# ---------------------------------------------------------------- asset checks
# Checks run after each materialisation of their asset; ERROR severity marks the run red.


def _partition_of(context: AssetCheckExecutionContext) -> date:
    # checks on partitioned assets run for the same partition as the materialisation
    return date.fromisoformat(context.partition_key)


@asset_check(asset=clean_trips, description="Quarantine share stays below 5% of delivered rows.")
def quarantine_rate_below_threshold(
    context: AssetCheckExecutionContext, warehouse_db: DuckDBWarehouse
) -> AssetCheckResult:
    day = _partition_of(context)
    with warehouse_db.connect() as con:
        q, c = con.execute(
            "SELECT (SELECT count(*) FROM quarantine_trips WHERE trip_date = $d), "
            "(SELECT count(*) FROM clean_trips WHERE trip_date = $d)",
            {"d": day},
        ).fetchone()
    rate = q / (q + c) if (q + c) else 1.0
    return AssetCheckResult(
        passed=rate < MAX_QUARANTINE_RATE,
        severity=AssetCheckSeverity.ERROR,
        metadata={"quarantine_rate": round(rate, 4), "partition": str(day)},
    )


@asset_check(asset=clean_trips, description="No duplicate trip ids and durations within bounds.")
def clean_trips_are_valid(
    context: AssetCheckExecutionContext, warehouse_db: DuckDBWarehouse
) -> AssetCheckResult:
    day = _partition_of(context)
    with warehouse_db.connect() as con:
        dupes, out_of_range = con.execute(
            f"""SELECT count(*) - count(DISTINCT trip_id),
                       count(*) FILTER (WHERE duration_min NOT BETWEEN {warehouse.MIN_MINUTES}
                                        AND {warehouse.MAX_MINUTES})
                FROM clean_trips WHERE trip_date = ?""",
            [day],
        ).fetchone()
    return AssetCheckResult(
        passed=dupes == 0 and out_of_range == 0,
        metadata={"duplicate_ids": int(dupes), "out_of_range": int(out_of_range)},
    )


@asset_check(
    asset=daily_station_metrics,
    description="Flow conservation: sum of net flow over all stations is zero for the day.",
)
def net_flow_is_conserved(
    context: AssetCheckExecutionContext, warehouse_db: DuckDBWarehouse
) -> AssetCheckResult:
    day = _partition_of(context)
    with warehouse_db.connect() as con:
        total, stations_n, departures = con.execute(
            "SELECT sum(net_flow), count(*), sum(departures) FROM daily_station_metrics "
            "WHERE metric_date = ?",
            [day],
        ).fetchone()
    return AssetCheckResult(
        passed=total == 0 and stations_n > 0 and departures > 0,
        metadata={"sum_net_flow": int(total or 0), "stations": int(stations_n)},
    )


ALL_ASSETS = [stations, raw_trips, clean_trips, daily_station_metrics, rebalancing_report]
ALL_CHECKS = [quarantine_rate_below_threshold, clean_trips_are_valid, net_flow_is_conserved]
PARTITIONED_KEYS = [AssetKey(k) for k in ("raw_trips", "clean_trips", "daily_station_metrics")]
