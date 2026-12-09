"""End-to-end tests against a real PostgreSQL (wal_level=logical). Skipped without PG_DSN."""

from __future__ import annotations

import psycopg
import pytest

from cdc.pipeline import run_sync, sync_once
from cdc.reconcile import reconcile_table
from cdc.sink import DuckDBSink
from cdc.source import ReplicationSource
from cdc.workload import TABLES, reset_source_schema, run_workload

SLOT, PUB = "pytest_slot", "pytest_pub"


@pytest.fixture
def env(pg_dsn: str):
    conn = psycopg.connect(pg_dsn, autocommit=True)
    source = ReplicationSource(conn, SLOT, PUB)
    source.drop_slot()
    conn.execute(f"DROP PUBLICATION IF EXISTS {PUB}")
    reset_source_schema(conn)
    source.ensure_publication(TABLES)
    source.ensure_slot()
    sink = DuckDBSink(":memory:", SLOT)
    yield conn, source, sink
    sink.close()
    source.drop_slot()
    conn.execute(f"DROP PUBLICATION IF EXISTS {PUB}")
    conn.close()


def _assert_in_sync(conn, sink) -> None:
    for t in TABLES:
        schema, table = t.split(".")
        diff = reconcile_table(conn, sink.con, schema, table)
        assert diff.ok, diff


def test_workload_replicates_exactly(env) -> None:
    conn, source, sink = env
    stats = run_workload(conn, 300, seed=7)
    result = run_sync(source, sink, batch_size=50)
    assert result.batches > 1
    assert result.changes == stats.inserts + stats.updates + stats.deletes
    assert source.lag_bytes() < 1024 * 1024
    _assert_in_sync(conn, sink)
    # the online ALTER TABLE ... ADD COLUMN reached the mirror
    cols = {r[0] for r in sink.con.execute("DESCRIBE mirror.orders").fetchall()}
    assert "sales_channel" in cols


def test_crash_before_ack_does_not_duplicate(env) -> None:
    conn, source, sink = env
    stats = run_workload(conn, 120, seed=3)
    crashed = sync_once(source, sink, batch_size=40, acknowledge=False)
    assert crashed.transactions > 0
    # slot still holds those changes; peek returns them again
    assert source.peek(1)
    result = run_sync(source, sink, batch_size=40)
    total = crashed.changes + result.changes
    assert total == stats.inserts + stats.updates + stats.deletes
    dupes = sink.con.execute(
        "SELECT count(*) FROM (SELECT commit_lsn, seq, table_name FROM cdc.changelog "
        "GROUP BY ALL HAVING count(*) > 1)"
    ).fetchone()[0]
    assert dupes == 0
    _assert_in_sync(conn, sink)


def test_replayed_batch_is_skipped_without_fast_forward(env) -> None:
    conn, source, sink = env
    run_workload(conn, 30, seed=1)
    first = sync_once(source, sink, batch_size=10_000, acknowledge=False)
    replay = sync_once(source, sink, batch_size=10_000)  # same transactions delivered again
    assert replay.transactions == 0
    assert replay.skipped_transactions == first.transactions
    _assert_in_sync(conn, sink)


def test_unchanged_toast_column_survives_update(env) -> None:
    conn, source, sink = env
    note = "Bitte beim Nachbarn abgeben. " * 200  # ~5.8 KB, stored out of line
    with conn.transaction():
        cid = conn.execute(
            "INSERT INTO shop.customers (full_name, city, created_at)"
            " VALUES ('Test', 'Frankfurt', now()) RETURNING customer_id"
        ).fetchone()[0]
        oid = conn.execute(
            "INSERT INTO shop.orders (customer_id, status, amount_eur, notes, created_at,"
            " updated_at) VALUES (%s, 'pending', 10, %s, now(), now()) RETURNING order_id",
            (cid, note),
        ).fetchone()[0]
    conn.execute("UPDATE shop.orders SET status = 'paid' WHERE order_id = %s", (oid,))
    run_sync(source, sink)
    got = sink.con.execute("SELECT status, notes FROM mirror.orders").fetchone()
    assert got == ("paid", note)
    # and the changelog row for the update was filled in, not left empty
    logged = sink.con.execute(
        "SELECT row ->> 'notes' FROM cdc.changelog WHERE op = 'update'"
    ).fetchone()[0]
    assert logged == note
