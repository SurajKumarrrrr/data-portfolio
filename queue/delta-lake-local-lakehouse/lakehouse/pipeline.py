"""End-to-end run: generate N daily batches, push each through bronze -> silver -> gold,
then demonstrate time travel, change data feed and table maintenance.

    python -m lakehouse.pipeline --days 7 --base-dir data
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from deltalake import DeltaTable

from lakehouse import bronze, gold, maintenance, silver
from lakehouse.config import LakePaths, read_df
from lakehouse.generate import GeneratorConfig, generate_batches, write_batches


def run_day(paths: LakePaths, landing_file: Path, ingest_time: datetime) -> dict:
    """Process one landing file through all three layers."""
    batch_date = bronze.batch_date_from_filename(landing_file)
    bronze_rows = bronze.ingest_file(landing_file, paths.bronze_orders, now=ingest_time)
    if bronze_rows == 0:
        return {"batch_date": batch_date.isoformat(), "skipped": True}
    raw = bronze.read_batch(paths.bronze_orders, batch_date)
    stats = silver.process_batch(raw, paths.silver_orders, paths.silver_quarantine)
    gold_rows = gold.refresh_gold(
        paths.silver_orders, paths.gold_daily_revenue, paths.gold_customer_summary
    )
    return {
        "batch_date": batch_date.isoformat(),
        "bronze_rows": bronze_rows,
        **asdict(stats),
        "silver_rows": DeltaTable(paths.silver_orders).count(),
        "silver_version": DeltaTable(paths.silver_orders).version(),
        **{f"gold_{k}_rows": v for k, v in gold_rows.items()},
    }


def run(base_dir: Path, days: int, seed: int = 42) -> dict:
    """Run the whole demo and return a JSON-serialisable summary."""
    paths = LakePaths(base_dir)
    paths.ensure()
    cfg = GeneratorConfig(seed=seed, days=days)
    files = write_batches(generate_batches(cfg), paths.landing)

    per_day = []
    for i, f in enumerate(files):
        ingest_time = datetime(2026, 11, 2, 6, 0, tzinfo=UTC) + timedelta(days=i)
        per_day.append(run_day(paths, f, ingest_time))

    # Idempotency: replaying the first file must be a no-op.
    replay = run_day(paths, files[0], datetime.now(UTC))

    silver_path = paths.silver_orders
    first_version = per_day[0]["silver_version"]
    latest_version = DeltaTable(silver_path).version()
    sample_order = "O000001"

    summary = {
        "days": per_day,
        "replay_of_first_file_skipped": bool(replay.get("skipped")),
        "time_travel": {
            "status_counts_after_day_1": maintenance.status_counts(silver_path, first_version),
            "status_counts_latest": maintenance.status_counts(silver_path),
            "sample_order": sample_order,
            "sample_status_after_day_1": (
                maintenance.order_as_of(silver_path, sample_order, first_version) or {}
            ).get("status"),
            "sample_status_latest": (
                maintenance.order_as_of(silver_path, sample_order, latest_version) or {}
            ).get("status"),
        },
        "silver_schema": [f.name for f in DeltaTable(silver_path).schema().fields],
        "change_feed_since_v1": maintenance.change_feed_summary(silver_path, 1)
        if latest_version >= 1
        else {},
        "silver_history": maintenance.history_frame(silver_path).to_dict("records"),
        "quarantine_reasons": (
            read_df(paths.silver_quarantine)["reason"]
            .str.split(":").str[0].value_counts().to_dict()
        ),
        # Maintenance runs last: vacuum deletes the files old versions point to,
        # so time travel to pre-vacuum versions is no longer possible afterwards.
        "maintenance_quarantine": maintenance.compact_and_vacuum(paths.silver_quarantine),
        "maintenance_silver": maintenance.compact_and_vacuum(silver_path),
        "gold_top_countries": (
            read_df(paths.gold_daily_revenue)
            .groupby("country")["net_revenue"].sum().round(2)
            .sort_values(ascending=False).to_dict()
        ),
    }
    return summary


def print_summary(summary: dict) -> None:
    print(f"{'date':<11} {'bronze':>6} {'malf':>5} {'inval':>5} {'dupes':>5} "
          f"{'ins':>5} {'upd':>5} {'stale':>5} {'silver':>6} {'v':>3} evolved")
    for d in summary["days"]:
        print(f"{d['batch_date']:<11} {d['bronze_rows']:>6} {d['malformed']:>5} "
              f"{d['invalid']:>5} {d['duplicates_in_batch']:>5} {d['inserted']:>5} "
              f"{d['updated']:>5} {d['skipped_stale']:>5} {d['silver_rows']:>6} "
              f"{d['silver_version']:>3} {d['schema_evolved']}")
    print("\nreplay of first file skipped:", summary["replay_of_first_file_skipped"])
    for key in ("time_travel", "silver_schema", "change_feed_since_v1", "quarantine_reasons",
                "maintenance_quarantine", "maintenance_silver",
                "gold_top_countries"):
        print(f"\n{key}:\n{json.dumps(summary[key], indent=2, default=str)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.base_dir.exists() and any(args.base_dir.iterdir()):
        raise SystemExit(f"{args.base_dir} is not empty - run `make clean` first")
    summary = run(args.base_dir, args.days, args.seed)
    print_summary(summary)
    out = args.base_dir / "run_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nsummary written to {out}")


if __name__ == "__main__":
    main()
