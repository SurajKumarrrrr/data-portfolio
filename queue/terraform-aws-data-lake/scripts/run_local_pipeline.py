"""End-to-end local run: generate raw deliveries -> Glue job per day -> Athena SQL on DuckDB.

Mirrors what the deployed stack does on AWS, with local folders standing in for the
raw and curated buckets. Writes a JSON summary to ``data/run_summary.json``.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

from datagen.generate import generate
from glue_jobs.clean_trips import run
from scripts.run_local_queries import run_queries

FIXED_INGESTED_AT = datetime(2026, 12, 1, 3, 15)


def run_pipeline(data_dir: Path, start: date, days: int, trips_per_day: int, seed: int) -> dict:
    raw = data_dir / "raw"
    curated = data_dir / "curated"
    generate(raw, start, days, trips_per_day, seed=seed)

    runs = []
    for offset in range(days):
        run_date = start + timedelta(days=offset)
        runs.append(
            run(
                source=str(raw / "trips"),
                target=str(curated / "trips"),
                quarantine=str(curated / "quarantine" / "trips"),
                run_date=run_date,
                ingested_at=FIXED_INGESTED_AT,
            )
        )

    # Idempotency check: re-run the first day and make sure nothing is duplicated.
    before = sum(len(list(p.glob("*.parquet"))) for p in (curated / "trips").iterdir())
    rerun = run(
        str(raw / "trips"),
        str(curated / "trips"),
        str(curated / "quarantine" / "trips"),
        start,
        ingested_at=FIXED_INGESTED_AT,
    )
    after = sum(len(list(p.glob("*.parquet"))) for p in (curated / "trips").iterdir())

    results = run_queries(curated / "trips")
    reasons: dict[str, int] = {}
    for r in runs:
        for k, v in r["reject_reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    return {
        "deliveries": days,
        "rows_in": sum(r["rows_in"] for r in runs),
        "rows_out": sum(r["rows_out"] for r in runs),
        "rows_rejected": sum(r["rows_rejected"] for r in runs),
        "rows_dropped_exact_duplicates": sum(r["rows_dropped_exact_duplicates"] for r in runs),
        "reject_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "partitions": len(list((curated / "trips").iterdir())),
        "parquet_files_before_rerun": before,
        "parquet_files_after_rerun": after,
        "rerun_rows_out_matches": rerun["rows_out"] == runs[0]["rows_out"],
        "queries": {k: v.to_dict(orient="records") for k, v in results.items()},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 16))
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--trips-per-day", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_pipeline(args.data_dir, args.start, args.days, args.trips_per_day, args.seed)
    out = args.data_dir / "run_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "queries"}, indent=2))
    for name, rows in summary["queries"].items():
        print(f"\n== {name}")
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
