"""Command line entry point: ``python -m scd2 <command>``."""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from scd2.generator import generate_snapshots, write_snapshots
from scd2.loader import OutOfOrderSnapshotError, SCD2Loader, as_of, history
from scd2.quality import reconcile, run_checks


def _connect(db: str) -> duckdb.DuckDBPyConnection:
    if db != ":memory:":
        Path(db).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(db)


def cmd_run(args: argparse.Namespace) -> int:
    """Generate snapshots, load them all, then prove correctness and idempotency."""
    db_path = Path(args.db)
    if args.db != ":memory:" and db_path.exists():
        db_path.unlink()  # the demo always starts from an empty warehouse
    snapshots = generate_snapshots(args.customers, args.days, seed=args.seed)
    if args.export_csv:
        write_snapshots(snapshots, Path(args.export_csv))
    con = _connect(args.db)
    loader = SCD2Loader(con)

    t0 = time.perf_counter()
    results = [loader.load_snapshot(df, day) for day, df in snapshots]
    load_seconds = time.perf_counter() - t0

    audit = con.execute(
        "SELECT snapshot_date, source_rows, new_keys, changed, deleted, reactivated, "
        "unchanged, type1_updates FROM load_audit ORDER BY load_id"
    ).df()
    print("Load audit (first 5 / last 2 loads):")
    print(pd.concat([audit.head(5), audit.tail(2)]).to_string(index=False))

    rows_before = con.execute("SELECT count(*) FROM dim_customer").fetchone()[0]
    rerun = [loader.load_snapshot(df, day) for day, df in snapshots]
    rows_after = con.execute("SELECT count(*) FROM dim_customer").fetchone()[0]

    out_of_order_rejected = False
    try:
        loader.load_snapshot(snapshots[0][1], date(2000, 1, 1))
    except OutOfOrderSnapshotError:
        out_of_order_rejected = True

    checks = run_checks(con)
    mismatches = reconcile(con, snapshots)
    stats = con.execute(
        """SELECT count(*) AS dim_rows,
                  count(DISTINCT customer_id) AS business_keys,
                  count(*) FILTER (WHERE is_current AND NOT is_deleted) AS active_now,
                  count(*) FILTER (WHERE is_current AND is_deleted) AS deleted_now,
                  max(n) AS max_versions_per_key
           FROM dim_customer
           JOIN (SELECT customer_id, count(*) AS n FROM dim_customer GROUP BY 1) USING (customer_id)
        """
    ).df().iloc[0].to_dict()
    busiest = con.execute(
        "SELECT customer_id FROM dim_customer GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1"
    ).fetchone()[0]

    summary = {
        "snapshots": len(snapshots),
        "source_rows_total": int(sum(r.source_rows for r in results)),
        "loads": int(sum(r.status == "loaded" for r in results)),
        "totals": {k: int(audit[k].sum()) for k in
                   ["new_keys", "changed", "deleted", "reactivated", "unchanged",
                    "type1_updates"]},
        "dimension": {k: int(v) for k, v in stats.items()},
        "load_seconds_total": round(load_seconds, 2),
        "load_ms_per_snapshot": round(1000 * load_seconds / len(snapshots), 1),
        "idempotent_rerun": {
            "skipped": int(sum(r.status == "skipped" for r in rerun)),
            "rows_before": int(rows_before),
            "rows_after": int(rows_after),
        },
        "out_of_order_snapshot_rejected": out_of_order_rejected,
        "integrity_checks": {c.name: c.violations for c in checks},
        "reconciliation_mismatched_keys": int(sum(mismatches.values())),
        "snapshots_reconciled": len(mismatches),
    }
    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    print(f"\nHistory of the most-changed key ({busiest}):")
    print(history(con, busiest).drop(columns=["customer_sk"]).to_string(index=False))
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2))

    ok = all(c.passed for c in checks) and summary["reconciliation_mismatched_keys"] == 0
    ok = ok and rows_before == rows_after and out_of_order_rejected
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_as_of(args: argparse.Namespace) -> int:
    con = _connect(args.db)
    df = as_of(con, date.fromisoformat(args.date))
    print(df.head(args.limit).to_string(index=False))
    print(f"\n{len(df)} active customers on {args.date}")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    con = _connect(args.db)
    print(history(con, args.customer_id).to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scd2", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="end-to-end demo on synthetic snapshots")
    run.add_argument("--customers", type=int, default=1000)
    run.add_argument("--days", type=int, default=30)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--db", default="data/warehouse.duckdb")
    run.add_argument("--export-csv", default=None, help="also write snapshots as CSV here")
    run.add_argument("--summary-json", default="data/run_summary.json")
    run.set_defaults(func=cmd_run)

    q = sub.add_parser("as-of", help="point-in-time view of the dimension")
    q.add_argument("date")
    q.add_argument("--db", default="data/warehouse.duckdb")
    q.add_argument("--limit", type=int, default=10)
    q.set_defaults(func=cmd_as_of)

    h = sub.add_parser("history", help="all versions of one customer")
    h.add_argument("customer_id")
    h.add_argument("--db", default="data/warehouse.duckdb")
    h.set_defaults(func=cmd_history)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
