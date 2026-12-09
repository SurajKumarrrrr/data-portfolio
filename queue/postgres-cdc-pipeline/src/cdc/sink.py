"""DuckDB analytics sink.

Two outputs per replicated table:

* ``mirror.<table>``  – current state of the source table (upserts / deletes applied), plus
  ``_cdc_lsn`` and ``_cdc_committed_at`` metadata columns.
* ``cdc.changelog``   – append-only history of every change (op, key, row as JSON), which is what
  you need for "what did this order look like last Tuesday" questions.

Each batch of source transactions is applied inside one DuckDB transaction together with the
new checkpoint LSN, so a crash can never leave data and checkpoint out of sync.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

import duckdb

from cdc.pgoutput import UNCHANGED_TOAST, Relation, RowChange, Transaction, Truncate, Value

# PostgreSQL type OID -> DuckDB type. Anything unknown is kept as text (lossless).
_OID_TYPES: dict[int, str] = {
    16: "BOOLEAN",
    20: "BIGINT",
    21: "SMALLINT",
    23: "INTEGER",
    25: "VARCHAR",
    114: "JSON",
    700: "REAL",
    701: "DOUBLE",
    1042: "VARCHAR",
    1043: "VARCHAR",
    1082: "DATE",
    1083: "TIME",
    1114: "TIMESTAMP",
    1184: "TIMESTAMPTZ",
    2950: "UUID",
    3802: "JSON",
}
NUMERIC_OID = 1700


def duckdb_type(type_oid: int, type_modifier: int) -> str:
    """Map a PostgreSQL column type to a DuckDB type, honouring numeric(p, s)."""
    if type_oid == NUMERIC_OID:
        if type_modifier < 4:  # unconstrained numeric
            return "DOUBLE"
        precision = ((type_modifier - 4) >> 16) & 0xFFFF
        scale = (type_modifier - 4) & 0xFFFF
        if precision > 38:
            return "DOUBLE"
        return f"DECIMAL({precision},{scale})"
    return _OID_TYPES.get(type_oid, "VARCHAR")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass
class ApplyResult:
    transactions: int = 0
    skipped_transactions: int = 0
    changes: int = 0


class DuckDBSink:
    MIRROR_SCHEMA = "mirror"

    def __init__(self, path: str, slot: str) -> None:
        self.con = duckdb.connect(path)
        self.con.execute("SET TimeZone = 'UTC'")
        self.slot = slot
        self._known_columns: dict[str, dict[str, str]] = {}
        self._init_metadata()

    def close(self) -> None:
        self.con.close()

    def _init_metadata(self) -> None:
        self.con.execute(f"CREATE SCHEMA IF NOT EXISTS {self.MIRROR_SCHEMA}")
        self.con.execute("CREATE SCHEMA IF NOT EXISTS cdc")
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS cdc.checkpoint ("
            " slot_name VARCHAR PRIMARY KEY, lsn BIGINT NOT NULL, updated_at TIMESTAMPTZ)"
        )
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS cdc.changelog ("
            " commit_lsn BIGINT, xid BIGINT, seq INTEGER, committed_at TIMESTAMPTZ,"
            " applied_at TIMESTAMPTZ, table_name VARCHAR, op VARCHAR,"
            " key JSON, row JSON)"
        )

    # --- checkpoint ----------------------------------------------------------------------
    def checkpoint(self) -> int:
        row = self.con.execute(
            "SELECT lsn FROM cdc.checkpoint WHERE slot_name = ?", [self.slot]
        ).fetchone()
        return int(row[0]) if row else 0

    def _save_checkpoint(self, lsn: int) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO cdc.checkpoint VALUES (?, ?, ?)",
            [self.slot, lsn, datetime.now(UTC)],
        )

    # --- schema --------------------------------------------------------------------------
    def _ensure_table(self, rel: Relation) -> dict[str, str]:
        """Create the mirror table or add columns that appeared in the source (schema drift)."""
        wanted = {c.name: duckdb_type(c.type_oid, c.type_modifier) for c in rel.columns}
        known = self._known_columns.get(rel.name)
        if known is None:
            existing = self.con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = ? AND table_name = ?",
                [self.MIRROR_SCHEMA, rel.name],
            ).fetchall()
            known = {name: dtype for name, dtype in existing}
        table = f"{self.MIRROR_SCHEMA}.{_q(rel.name)}"
        if not known:
            cols = ", ".join(f"{_q(n)} {t}" for n, t in wanted.items())
            self.con.execute(
                f"CREATE TABLE {table} ({cols}, _cdc_lsn BIGINT, _cdc_committed_at TIMESTAMPTZ)"
            )
            known = {**wanted, "_cdc_lsn": "BIGINT", "_cdc_committed_at": "TIMESTAMPTZ"}
        else:
            for name, dtype in wanted.items():
                if name not in known:
                    self.con.execute(f"ALTER TABLE {table} ADD COLUMN {_q(name)} {dtype}")
                    known[name] = dtype
        self._known_columns[rel.name] = known
        return wanted

    # --- apply ---------------------------------------------------------------------------
    def apply(self, txns: list[Transaction]) -> ApplyResult:
        """Apply committed source transactions atomically; skip ones already applied."""
        result = ApplyResult()
        if not txns:
            return result
        checkpoint = self.checkpoint()
        now = datetime.now(UTC)
        self.con.execute("BEGIN TRANSACTION")
        try:
            for txn in txns:
                if txn.end_lsn <= checkpoint:
                    result.skipped_transactions += 1
                    continue
                for seq, change in enumerate(txn.changes):
                    if isinstance(change, Truncate):
                        self._apply_truncate(change, txn, seq, now)
                    else:
                        self._apply_row(change, txn, seq, now)
                    result.changes += 1
                result.transactions += 1
                checkpoint = txn.end_lsn
            self._save_checkpoint(checkpoint)
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            self._known_columns.clear()  # DDL may have been rolled back too
            raise
        return result

    def _apply_row(self, ch: RowChange, txn: Transaction, seq: int, now: datetime) -> None:
        rel = ch.relation
        types = self._ensure_table(rel)
        table = f"{self.MIRROR_SCHEMA}.{_q(rel.name)}"
        keys = rel.key_columns or tuple(types)  # no key -> match on full row

        key_source = ch.old if ch.old is not None else ch.new
        assert key_source is not None
        key = {k: key_source[k] for k in keys}

        new_row = dict(ch.new) if ch.new is not None else None
        if new_row is not None and any(v is UNCHANGED_TOAST for v in new_row.values()):
            new_row = self._fill_unchanged(table, types, key, new_row)

        if ch.op in ("update", "delete"):
            self._delete(table, types, key)
        if new_row is not None:
            if ch.op == "insert":
                # Defensive: makes a replayed insert idempotent even without the checkpoint.
                self._delete(table, types, {k: new_row[k] for k in keys})
            cols = list(new_row)
            placeholders = ", ".join(f"CAST(? AS {types[c]})" for c in cols)
            self.con.execute(
                f"INSERT INTO {table} ({', '.join(_q(c) for c in cols)}, _cdc_lsn,"
                f" _cdc_committed_at) VALUES ({placeholders}, ?, ?)",
                [_cast_input(new_row[c], types[c]) for c in cols]
                + [txn.commit_lsn, txn.commit_ts],
            )
        self.con.execute(
            "INSERT INTO cdc.changelog VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                txn.commit_lsn,
                txn.xid,
                seq,
                txn.commit_ts,
                now,
                rel.name,
                ch.op,
                json.dumps(key),
                json.dumps(new_row) if new_row is not None else None,
            ],
        )

    def _apply_truncate(self, tr: Truncate, txn: Transaction, seq: int, now: datetime) -> None:
        for rel in tr.relations:
            self._ensure_table(rel)
            self.con.execute(f"DELETE FROM {self.MIRROR_SCHEMA}.{_q(rel.name)}")
            self.con.execute(
                "INSERT INTO cdc.changelog VALUES (?, ?, ?, ?, ?, ?, 'truncate', NULL, NULL)",
                [txn.commit_lsn, txn.xid, seq, txn.commit_ts, now, rel.name],
            )

    def _where(self, types: dict[str, str], key: dict[str, Value]) -> tuple[str, list]:
        clause = " AND ".join(
            f"{_q(k)} IS NOT DISTINCT FROM CAST(? AS {types[k]})" for k in key
        )
        return clause, [_cast_input(v, types[k]) for k, v in key.items()]

    def _delete(self, table: str, types: dict[str, str], key: dict[str, Value]) -> None:
        clause, params = self._where(types, key)
        self.con.execute(f"DELETE FROM {table} WHERE {clause}", params)

    def _fill_unchanged(
        self, table: str, types: dict[str, str], key: dict[str, Value], row: dict[str, Value]
    ) -> dict[str, Value]:
        """Replace UNCHANGED_TOAST markers with the value currently stored in the mirror."""
        missing = [c for c, v in row.items() if v is UNCHANGED_TOAST]
        clause, params = self._where(types, key)
        found = self.con.execute(
            f"SELECT {', '.join(f'CAST({_q(c)} AS VARCHAR)' for c in missing)}"
            f" FROM {table} WHERE {clause}",
            params,
        ).fetchone()
        filled = dict(row)
        for i, c in enumerate(missing):
            filled[c] = found[i] if found else None
        return filled


def _cast_input(value: Value, dtype: str) -> str | None:
    """pgoutput sends text; booleans arrive as 't'/'f'. Everything else DuckDB casts itself."""
    if value is None or value is UNCHANGED_TOAST:
        return None
    assert isinstance(value, str)
    if dtype == "BOOLEAN":
        return "true" if value == "t" else "false" if value == "f" else value
    return value
