"""Command line entry point: ``python -m cdc <command>``.

Commands: setup | workload | sync | report | reconcile | demo
Configuration comes from environment variables (see ``Settings``).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

from cdc.lsn import int_to_lsn
from cdc.pipeline import run_sync, sync_once
from cdc.reconcile import reconcile_table
from cdc.report import format_report, run_report
from cdc.sink import DuckDBSink
from cdc.source import ReplicationSource
from cdc.workload import TABLES, reset_source_schema, run_workload


@dataclass(frozen=True)
class Settings:
    pg_dsn: str = os.environ.get(
        "PG_DSN", "postgresql://postgres:postgres@localhost:5432/postgres"
    )
    duckdb_path: str = os.environ.get("DUCKDB_PATH", "output/analytics.duckdb")
    slot: str = os.environ.get("CDC_SLOT", "analytics_slot")
    publication: str = os.environ.get("CDC_PUBLICATION", "analytics_pub")


def _connect(s: Settings) -> psycopg.Connection:
    return psycopg.connect(s.pg_dsn, autocommit=True)


def cmd_setup(s: Settings) -> None:
    """Reset source schema, publication, slot and sink (destructive, for the demo)."""
    with _connect(s) as conn:
        source = ReplicationSource(conn, s.slot, s.publication)
        source.drop_slot()
        conn.execute(f'DROP PUBLICATION IF EXISTS "{s.publication}"')
        reset_source_schema(conn)
        source.ensure_publication(TABLES)
        info = source.ensure_slot()
    Path(s.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
    Path(s.duckdb_path).unlink(missing_ok=True)
    print(f"slot {s.slot} created at {int_to_lsn(info.confirmed_flush_lsn)}")


def cmd_workload(s: Settings, transactions: int, seed: int) -> None:
    with _connect(s) as conn:
        stats = run_workload(conn, transactions, seed=seed)
    print(
        f"workload: {stats.transactions} txns, {stats.inserts} inserts, "
        f"{stats.updates} updates, {stats.deletes} deletes, "
        f"{stats.schema_changes} schema change(s); by table {stats.by_table}"
    )


def cmd_sync(s: Settings, batch_size: int, simulate_crash: bool = False) -> None:
    sink = DuckDBSink(s.duckdb_path, s.slot)
    with _connect(s) as conn:
        source = ReplicationSource(conn, s.slot, s.publication)
        source.ensure_slot()
        print(f"slot lag before sync: {source.lag_bytes():,} bytes")
        if simulate_crash:
            crashed = sync_once(source, sink, batch_size, acknowledge=False)
            print(
                f"simulated crash: applied {crashed.transactions} txns ({crashed.changes} changes) "
                "to the sink but did NOT advance the slot"
            )
        stats = run_sync(source, sink, batch_size=batch_size)
        print(
            f"sync: {stats.batches} batches, {stats.transactions} txns applied, "
            f"{stats.skipped_transactions} already-applied txns skipped, "
            f"{stats.changes} changes in {stats.seconds:.2f}s "
            f"({stats.changes_per_second:,.0f} changes/s)"
        )
        print(f"slot lag after sync: {source.lag_bytes():,} bytes")
    sink.close()


def cmd_reconcile(s: Settings) -> bool:
    sink = DuckDBSink(s.duckdb_path, s.slot)
    all_ok = True
    with _connect(s) as conn:
        for t in TABLES:
            schema, table = t.split(".")
            d = reconcile_table(conn, sink.con, schema, table)
            all_ok &= d.ok
            print(
                f"reconcile {d.table}: source={d.source_rows} sink={d.sink_rows} "
                f"missing={d.missing_in_sink} extra={d.extra_in_sink} "
                f"mismatched={d.value_mismatches} -> {'OK' if d.ok else 'MISMATCH'}"
            )
    dupes = sink.con.execute(
        "SELECT count(*) FROM (SELECT commit_lsn, seq, table_name FROM cdc.changelog"
        " GROUP BY ALL HAVING count(*) > 1)"
    ).fetchone()[0]
    print(f"duplicate changelog entries: {dupes}")
    sink.close()
    return all_ok and dupes == 0


def cmd_report(s: Settings) -> None:
    sink = DuckDBSink(s.duckdb_path, s.slot)
    print(format_report(run_report(sink.con)))
    sink.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cdc", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    w = sub.add_parser("workload")
    w.add_argument("--transactions", type=int, default=2000)
    w.add_argument("--seed", type=int, default=42)
    sy = sub.add_parser("sync")
    sy.add_argument("--batch-size", type=int, default=1000)
    sy.add_argument("--simulate-crash", action="store_true")
    sub.add_parser("report")
    sub.add_parser("reconcile")
    d = sub.add_parser("demo", help="setup + workload + crash/resume sync + reconcile + report")
    d.add_argument("--transactions", type=int, default=2000)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    s = Settings()
    if args.command == "setup":
        cmd_setup(s)
    elif args.command == "workload":
        cmd_workload(s, args.transactions, args.seed)
    elif args.command == "sync":
        cmd_sync(s, args.batch_size, args.simulate_crash)
    elif args.command == "report":
        cmd_report(s)
    elif args.command == "reconcile":
        return 0 if cmd_reconcile(s) else 1
    elif args.command == "demo":
        cmd_setup(s)
        cmd_workload(s, args.transactions, args.seed)
        cmd_sync(s, args.batch_size, simulate_crash=True)
        ok = cmd_reconcile(s)
        cmd_report(s)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
