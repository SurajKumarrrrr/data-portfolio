"""Command-line backfill: materialise a date range in-process and write a results report.

    python -m bikeflow.pipeline --start 2026-06-01 --days 28

This uses Dagster's in-process executor (no daemon or webserver needed), so it runs the same
asset code and checks that the schedule would run in production.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

from dagster import AssetKey, DagsterInstance, materialize

from bikeflow import warehouse
from bikeflow.assets import ALL_ASSETS, ALL_CHECKS, PARTITIONED_KEYS, DuckDBWarehouse


def run_partition(day: date, resource: DuckDBWarehouse, instance: DagsterInstance) -> dict:
    """Materialise the partitioned assets (and their checks) for one day."""
    result = materialize(
        [*ALL_ASSETS, *ALL_CHECKS],
        selection=PARTITIONED_KEYS,
        partition_key=day.isoformat(),
        resources={"warehouse_db": resource},
        instance=instance,
        raise_on_error=False,
    )
    checks = result.get_asset_check_evaluations()
    return {
        "success": result.success,
        "checks_passed": sum(c.passed for c in checks),
        "checks_total": len(checks),
        "failed_checks": [c.check_name for c in checks if not c.passed],
    }


def run_unpartitioned(keys: list[str], resource: DuckDBWarehouse, instance: DagsterInstance):
    return materialize(
        [*ALL_ASSETS, *ALL_CHECKS],
        selection=[AssetKey(k) for k in keys],
        resources={"warehouse_db": resource},
        instance=instance,
    )


def backfill(start: date, days: int, db_path: str, seed: int = 42) -> dict:
    """Run stations -> N daily partitions -> report, then an idempotency re-run of day 1."""
    resource = DuckDBWarehouse(path=db_path, seed=seed)
    instance = DagsterInstance.ephemeral()
    t0 = time.perf_counter()
    run_unpartitioned(["stations"], resource, instance)
    partitions = []
    for i in range(days):
        day = start + timedelta(days=i)
        partitions.append({"partition": day.isoformat(), **run_partition(day, resource, instance)})
    backfill_seconds = time.perf_counter() - t0
    run_unpartitioned(["rebalancing_report"], resource, instance)

    with resource.connect() as con:
        before = _table_counts(con)
    rerun = run_partition(start, resource, instance)  # same partition again
    with resource.connect() as con:
        after = _table_counts(con)
        report = warehouse.rebalancing_report(con)
        reasons = dict(
            con.execute("SELECT reason, count(*) FROM quarantine_trips GROUP BY 1 ORDER BY 1")
            .fetchall()
        )
        kind_flow = con.execute(
            """SELECT s.kind, round(avg(m.morning_net_flow), 1) AS avg_morning_net_flow,
                      round(avg(m.net_flow), 1) AS avg_daily_net_flow
               FROM daily_station_metrics m JOIN stations s USING (station_id)
               GROUP BY 1 ORDER BY 2"""
        ).df()

    return {
        "start": start.isoformat(),
        "days": days,
        "seed": seed,
        "partitions_succeeded": sum(p["success"] for p in partitions),
        "checks_passed": sum(p["checks_passed"] for p in partitions),
        "checks_total": sum(p["checks_total"] for p in partitions),
        "backfill_seconds": round(backfill_seconds, 1),
        "table_counts": after,
        "quarantine_reasons": reasons,
        "quarantine_rate": round(
            after["quarantine_trips"] / after["raw_trips"], 4
        ) if after["raw_trips"] else 0.0,
        "idempotent_rerun": {"success": rerun["success"], "counts_unchanged": before == after},
        "morning_flow_by_kind": kind_flow.to_dict("records"),
        "rebalancing_top": report.to_dict("records"),
        "partitions": partitions,
    }


def _table_counts(con) -> dict[str, int]:
    tables = ["stations", "raw_trips", "clean_trips", "quarantine_trips", "daily_station_metrics"]
    return {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}


def write_report(summary: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    lines = [
        f"# Backfill {summary['start']} + {summary['days']} days (seed {summary['seed']})",
        "",
        f"- partitions succeeded: {summary['partitions_succeeded']}/{summary['days']}",
        f"- asset checks passed: {summary['checks_passed']}/{summary['checks_total']}",
        f"- backfill wall time: {summary['backfill_seconds']} s",
        f"- quarantine rate: {summary['quarantine_rate']:.2%} {summary['quarantine_reasons']}",
        f"- idempotent re-run: {summary['idempotent_rerun']}",
        "",
        "| table | rows |",
        "|---|---:|",
        *[f"| {k} | {v:,} |" for k, v in summary["table_counts"].items()],
        "",
        "| station kind | avg morning net flow | avg daily net flow |",
        "|---|---:|---:|",
        *[
            f"| {r['kind']} | {r['avg_morning_net_flow']} | {r['avg_daily_net_flow']} |"
            for r in summary["morning_flow_by_kind"]
        ],
        "",
        "| station | kind | avg departures | avg net flow | imbalance/capacity | action |",
        "|---|---|---:|---:|---:|---|",
        *[
            f"| {r['station_name']} | {r['kind']} | {r['avg_departures']} | "
            f"{r['avg_net_flow']} | {r['imbalance_share']} | {r['action']} |"
            for r in summary["rebalancing_top"][:5]
        ],
    ]
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 6, 1))
    parser.add_argument("--days", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--db", default="artifacts/bikeflow.duckdb")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    Path(args.db).unlink(missing_ok=True)  # fresh warehouse so results are reproducible
    summary = backfill(args.start, args.days, args.db, args.seed)
    path = write_report(summary, args.out)
    print(path.read_text())


if __name__ == "__main__":
    main()
