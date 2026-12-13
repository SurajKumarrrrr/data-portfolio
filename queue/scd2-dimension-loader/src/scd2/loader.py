"""SCD Type 2 loader for the customer dimension.

The heavy lifting is plain SQL (``sql/merge.sql``); Python is responsible for
input validation, ordering/idempotency guarantees, transactions and auditing.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from importlib import resources

import duckdb
import pandas as pd

SOURCE_COLUMNS = ["customer_id", "name", "email", "city", "segment"]
MERGE_STEPS = [
    "stage", "classify", "type1_update", "insert_versions", "insert_tombstones", "expire",
]


class SnapshotValidationError(ValueError):
    """The incoming snapshot violates the source contract."""


class OutOfOrderSnapshotError(ValueError):
    """A snapshot older than the latest loaded one was offered."""


@dataclass(frozen=True)
class LoadResult:
    """Outcome of loading one snapshot."""

    snapshot_date: date
    status: str  # "loaded" | "skipped"
    load_id: int | None = None
    source_rows: int = 0
    new_keys: int = 0
    changed: int = 0
    deleted: int = 0
    reactivated: int = 0
    unchanged: int = 0
    type1_updates: int = 0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["snapshot_date"] = self.snapshot_date.isoformat()
        return d


def _read_sql(name: str) -> str:
    return resources.files("scd2").joinpath("sql", name).read_text(encoding="utf-8")


def parse_named_statements(sql: str) -> dict[str, str]:
    """Split a file of ``-- name: <id>`` blocks into {id: statement}."""
    parts = re.split(r"^--\s*name:\s*(\w+)\s*$", sql, flags=re.MULTILINE)
    statements: dict[str, str] = {}
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        lines = [ln for ln in body.strip().splitlines() if not ln.lstrip().startswith("--")]
        statements[name] = "\n".join(lines).strip().rstrip(";")
    return statements


def validate_snapshot(df: pd.DataFrame) -> None:
    """Enforce the source contract before anything touches the warehouse."""
    missing = [c for c in SOURCE_COLUMNS if c not in df.columns]
    if missing:
        raise SnapshotValidationError(f"missing columns: {missing}")
    ids = df["customer_id"].astype("string").str.strip()
    if ids.isna().any() or (ids == "").any():
        raise SnapshotValidationError("customer_id must not be null or empty")
    dupes = ids[ids.duplicated()].unique().tolist()
    if dupes:
        raise SnapshotValidationError(f"duplicate customer_id values: {dupes[:5]}")
    names = df["name"].astype("string").str.strip()
    if names.isna().any() or (names == "").any():
        raise SnapshotValidationError("name must not be null or empty")


class SCD2Loader:
    """Loads full daily snapshots of the customer source into ``dim_customer``."""

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self.con = con
        self.con.execute(_read_sql("ddl.sql"))
        self._steps = parse_named_statements(_read_sql("merge.sql"))
        missing = set(MERGE_STEPS) - set(self._steps)
        if missing:
            raise RuntimeError(f"merge.sql is missing steps: {sorted(missing)}")

    # -- state ---------------------------------------------------------------
    def loaded_dates(self) -> list[date]:
        rows = self.con.execute(
            "SELECT snapshot_date FROM load_audit ORDER BY snapshot_date"
        ).fetchall()
        return [r[0] for r in rows]

    def _next_load_id(self) -> int:
        return int(self.con.execute("SELECT coalesce(max(load_id), 0) + 1 FROM load_audit")
                   .fetchone()[0])

    # -- main entry point ----------------------------------------------------
    def load_snapshot(self, df: pd.DataFrame, snapshot_date: date) -> LoadResult:
        """Merge one full snapshot. Re-loading an already loaded date is a no-op."""
        validate_snapshot(df)
        loaded = self.loaded_dates()
        if snapshot_date in loaded:
            return LoadResult(snapshot_date=snapshot_date, status="skipped")
        if loaded and snapshot_date < loaded[-1]:
            raise OutOfOrderSnapshotError(
                f"snapshot {snapshot_date} is older than last loaded {loaded[-1]}"
            )

        load_id = self._next_load_id()
        params = {"snapshot_date": snapshot_date, "load_id": load_id}
        src = df[SOURCE_COLUMNS].astype("string")

        self.con.begin()
        try:
            self.con.register("src_snapshot", src)
            for step in MERGE_STEPS:
                sql = self._steps[step]
                needed = {k: v for k, v in params.items() if f"${k}" in sql}
                if needed:
                    self.con.execute(sql, needed)
                else:
                    self.con.execute(sql)
                if step == "classify":
                    counts = self._action_counts()
            result = LoadResult(
                snapshot_date=snapshot_date,
                status="loaded",
                load_id=load_id,
                source_rows=len(src),
                **counts,
            )
            self.con.execute(
                """INSERT INTO load_audit (load_id, snapshot_date, source_rows, new_keys,
                       changed, deleted, reactivated, unchanged, type1_updates)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [load_id, snapshot_date, result.source_rows, result.new_keys, result.changed,
                 result.deleted, result.reactivated, result.unchanged, result.type1_updates],
            )
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise
        finally:
            self.con.unregister("src_snapshot")
        return result

    def _action_counts(self) -> dict[str, int]:
        row = self.con.execute(
            """SELECT
                   count(*) FILTER (WHERE action = 'new'),
                   count(*) FILTER (WHERE action = 'changed'),
                   count(*) FILTER (WHERE action = 'deleted'),
                   count(*) FILTER (WHERE action = 'reactivated'),
                   count(*) FILTER (WHERE action = 'unchanged'),
                   count(*) FILTER (WHERE name_changed)
               FROM stg_actions"""
        ).fetchone()
        keys = ["new_keys", "changed", "deleted", "reactivated", "unchanged", "type1_updates"]
        return dict(zip(keys, (int(v) for v in row), strict=True))


# -- read helpers -------------------------------------------------------------
def as_of(con: duckdb.DuckDBPyConnection, day: date, include_deleted: bool = False) -> pd.DataFrame:
    """Point-in-time view of the dimension: the version valid on ``day``."""
    sql = """
        SELECT customer_id, name, email, city, segment
        FROM dim_customer
        WHERE valid_from <= $day AND valid_to > $day
    """
    if not include_deleted:
        sql += " AND NOT is_deleted"
    return con.execute(sql + " ORDER BY customer_id", {"day": day}).df()


def history(con: duckdb.DuckDBPyConnection, customer_id: str) -> pd.DataFrame:
    """All versions of one business key, oldest first."""
    return con.execute(
        """SELECT customer_sk, customer_id, name, email, city, segment,
                  valid_from, valid_to, is_current, is_deleted, load_id
           FROM dim_customer WHERE customer_id = ? ORDER BY valid_from""",
        [customer_id],
    ).df()
