"""DuckDB sink: idempotent upserts keyed on ``id`` plus a run-audit table."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any

import duckdb

from ingest.timeutil import format_ts, parse_ts

DDL = """
CREATE TABLE IF NOT EXISTS orders (
    id           BIGINT PRIMARY KEY,
    customer_id  BIGINT NOT NULL,
    amount       DECIMAL(12, 2) NOT NULL,
    status       VARCHAR NOT NULL,
    updated_at   TIMESTAMP NOT NULL,       -- UTC
    _ingested_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
    _run_id      VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id        VARCHAR PRIMARY KEY,
    mode          VARCHAR NOT NULL,
    since         VARCHAR,
    new_watermark VARCHAR,
    pages         INTEGER NOT NULL,
    fetched       INTEGER NOT NULL,
    inserted      INTEGER NOT NULL,
    updated       INTEGER NOT NULL,
    unchanged     INTEGER NOT NULL,
    retries       INTEGER NOT NULL,
    finished_at   TIMESTAMP NOT NULL DEFAULT current_timestamp
);
"""

# Only overwrite when the incoming version is newer: replays and out-of-order pages are no-ops.
UPSERT = """
INSERT INTO orders (id, customer_id, amount, status, updated_at, _run_id)
SELECT id, customer_id, amount, status, updated_at, ? FROM staging
ON CONFLICT (id) DO UPDATE SET
    customer_id  = excluded.customer_id,
    amount       = excluded.amount,
    status       = excluded.status,
    updated_at   = excluded.updated_at,
    _ingested_at = now()::TIMESTAMP,
    _run_id      = excluded._run_id
WHERE excluded.updated_at > orders.updated_at
"""


@dataclass(frozen=True)
class UpsertCounts:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0

    def __add__(self, other: UpsertCounts) -> UpsertCounts:
        return UpsertCounts(
            self.inserted + other.inserted,
            self.updated + other.updated,
            self.unchanged + other.unchanged,
        )


class DuckDBSink:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute(DDL)

    def close(self) -> None:
        self.con.close()

    def upsert(self, records: Sequence[dict[str, Any]], run_id: str) -> UpsertCounts:
        """Upsert one page atomically and report how many rows were new/changed/stale."""
        if not records:
            return UpsertCounts()
        rows = [
            (
                int(r["id"]),
                int(r["customer_id"]),
                float(r["amount"]),
                str(r["status"]),
                parse_ts(r["updated_at"]).replace(tzinfo=None),
            )
            for r in records
        ]
        con = self.con
        con.execute("BEGIN TRANSACTION")
        try:
            con.execute(
                "CREATE OR REPLACE TEMP TABLE staging (id BIGINT, customer_id BIGINT, "
                "amount DECIMAL(12,2), status VARCHAR, updated_at TIMESTAMP)"
            )
            # One multi-row INSERT is far faster in DuckDB than executemany().
            values = ", ".join(["(?, ?, ?, ?, ?)"] * len(rows))
            con.execute(f"INSERT INTO staging VALUES {values}", [v for r in rows for v in r])
            inserted, updated = con.execute(
                """
                SELECT count(*) FILTER (WHERE o.id IS NULL),
                       count(*) FILTER (WHERE o.id IS NOT NULL AND s.updated_at > o.updated_at)
                FROM staging s LEFT JOIN orders o USING (id)
                """
            ).fetchone()
            con.execute(UPSERT, [run_id])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        return UpsertCounts(inserted, updated, len(rows) - inserted - updated)

    def log_run(self, row: dict[str, Any]) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        self.con.execute(
            f"INSERT OR REPLACE INTO ingestion_runs ({cols}) VALUES ({marks})", list(row.values())
        )

    def row_count(self) -> int:
        return self.con.execute("SELECT count(*) FROM orders").fetchone()[0]

    def snapshot(self) -> dict[int, tuple[str, str, float]]:
        """id -> (updated_at, status, amount), comparable with ``FakeOrdersAPI.snapshot``."""
        rows = self.con.execute(
            "SELECT id, updated_at, status, amount FROM orders"
        ).fetchall()
        return {
            rid: (format_ts(ts.replace(tzinfo=UTC)), status, float(amount))
            for rid, ts, status, amount in rows
        }
