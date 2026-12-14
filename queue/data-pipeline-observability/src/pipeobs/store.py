"""SQLite-backed store for pipeline run metadata and alert state.

All timestamps are stored as UTC ISO-8601 strings so they sort lexicographically.
Every read accepts an ``as_of`` timestamp: runs that started later are invisible and
runs that finished later are reported as still RUNNING. That makes it possible to
replay checks over a recorded history exactly as they would have run live.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pipeobs.models import Run, RunStatus, Severity

SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id        TEXT PRIMARY KEY,
    pipeline      TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL,
    rows_written  INTEGER,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS ix_runs_pipeline_started
    ON pipeline_runs (pipeline, started_at);

CREATE TABLE IF NOT EXISTS alert_state (
    alert_key     TEXT PRIMARY KEY,
    status        TEXT NOT NULL,
    last_sent_at  TEXT
);

CREATE TABLE IF NOT EXISTS alert_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    sent_at       TEXT NOT NULL,
    alert_key     TEXT NOT NULL,
    event         TEXT NOT NULL,
    status        TEXT NOT NULL,
    message       TEXT NOT NULL
);
"""


def to_iso(ts: datetime) -> str:
    if ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware (UTC)")
    return ts.astimezone(UTC).isoformat(timespec="seconds")


def from_iso(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


@dataclass(frozen=True)
class AlertState:
    status: Severity
    last_sent_at: datetime | None


class MetadataStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ---- writes -----------------------------------------------------------------
    def start_run(self, pipeline: str, started_at: datetime, run_id: str | None = None) -> str:
        run_id = run_id or uuid.uuid4().hex
        with self.conn:
            self.conn.execute(
                "INSERT INTO pipeline_runs (run_id, pipeline, started_at, status) VALUES (?, ?, ?, ?)",
                (run_id, pipeline, to_iso(started_at), RunStatus.RUNNING.value),
            )
        return run_id

    def finish_run(
        self,
        run_id: str,
        finished_at: datetime,
        status: RunStatus,
        rows_written: int | None = None,
        error: str | None = None,
    ) -> None:
        if status is RunStatus.RUNNING:
            raise ValueError("finish_run needs a terminal status")
        with self.conn:
            cur = self.conn.execute(
                "UPDATE pipeline_runs SET finished_at = ?, status = ?, rows_written = ?, error = ? WHERE run_id = ?",
                (to_iso(finished_at), status.value, rows_written, error, run_id),
            )
        if cur.rowcount != 1:
            raise KeyError(f"unknown run_id {run_id}")

    def record_run(
        self,
        pipeline: str,
        started_at: datetime,
        finished_at: datetime,
        status: RunStatus,
        rows_written: int | None = None,
        error: str | None = None,
    ) -> str:
        """Convenience for backfills: insert a complete run in one call."""
        run_id = self.start_run(pipeline, started_at)
        self.finish_run(run_id, finished_at, status, rows_written, error)
        return run_id

    # ---- reads ------------------------------------------------------------------
    def pipelines(self) -> list[str]:
        rows = self.conn.execute("SELECT DISTINCT pipeline FROM pipeline_runs ORDER BY 1")
        return [r[0] for r in rows]

    def runs(
        self,
        pipeline: str,
        as_of: datetime,
        limit: int = 100,
        status: RunStatus | None = None,
    ) -> list[Run]:
        """Runs visible at ``as_of``, newest first. ``status`` filters on the as-of status."""
        now = to_iso(as_of)
        # The CASE masks future completions so a replay sees the world as it was.
        sql = """
            SELECT run_id, pipeline, started_at,
                   CASE WHEN finished_at <= :now THEN finished_at END AS finished_at,
                   CASE WHEN finished_at <= :now THEN status ELSE 'running' END AS status,
                   CASE WHEN finished_at <= :now THEN rows_written END AS rows_written,
                   CASE WHEN finished_at <= :now THEN error END AS error
            FROM pipeline_runs
            WHERE pipeline = :pipeline AND started_at <= :now
        """
        params: dict[str, object] = {"now": now, "pipeline": pipeline, "limit": limit}
        if status is not None:
            sql = f"SELECT * FROM ({sql}) WHERE status = :status"
            params["status"] = status.value
        sql += " ORDER BY started_at DESC LIMIT :limit"
        return [
            Run(
                run_id=r[0],
                pipeline=r[1],
                started_at=from_iso(r[2]),  # type: ignore[arg-type]
                finished_at=from_iso(r[3]),
                status=RunStatus(r[4]),
                rows_written=r[5],
                error=r[6],
            )
            for r in self.conn.execute(sql, params)
        ]

    def last_success(self, pipeline: str, as_of: datetime) -> Run | None:
        runs = self.runs(pipeline, as_of, limit=1, status=RunStatus.SUCCESS)
        return runs[0] if runs else None

    # ---- alert state ------------------------------------------------------------
    def get_alert_state(self, key: str) -> AlertState | None:
        row = self.conn.execute("SELECT status, last_sent_at FROM alert_state WHERE alert_key = ?", (key,)).fetchone()
        return None if row is None else AlertState(Severity(row[0]), from_iso(row[1]))

    def set_alert_state(self, key: str, status: Severity, last_sent_at: datetime | None) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO alert_state (alert_key, status, last_sent_at) VALUES (?, ?, ?) "
                "ON CONFLICT(alert_key) DO UPDATE SET status = excluded.status, "
                "last_sent_at = excluded.last_sent_at",
                (key, status.value, None if last_sent_at is None else to_iso(last_sent_at)),
            )

    def log_alert(self, sent_at: datetime, key: str, event: str, status: Severity, message: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO alert_log (sent_at, alert_key, event, status, message) VALUES (?, ?, ?, ?, ?)",
                (to_iso(sent_at), key, event, status.value, message),
            )

    def alert_log(self) -> list[tuple[datetime, str, str, str]]:
        rows = self.conn.execute("SELECT sent_at, alert_key, event, status FROM alert_log ORDER BY id")
        return [(from_iso(r[0]), r[1], r[2], r[3]) for r in rows]  # type: ignore[misc]
