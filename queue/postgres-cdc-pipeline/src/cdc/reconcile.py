"""Row-level reconciliation between the PostgreSQL source and the DuckDB mirror."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import duckdb
import psycopg
from psycopg import sql


@dataclass
class TableDiff:
    table: str
    source_rows: int
    sink_rows: int
    missing_in_sink: int
    extra_in_sink: int
    value_mismatches: int

    @property
    def ok(self) -> bool:
        return (
            self.source_rows == self.sink_rows
            and self.missing_in_sink == self.extra_in_sink == self.value_mismatches == 0
        )


def _norm(value: object) -> object:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat() if value.tzinfo else value.isoformat()
    if isinstance(value, Decimal):
        return value.normalize()
    return value


def reconcile_table(
    pg: psycopg.Connection, duck: duckdb.DuckDBPyConnection, schema: str, table: str
) -> TableDiff:
    """Compare every row of ``schema.table`` with ``mirror.table`` by primary key."""
    cols = [
        r[0]
        for r in pg.execute(
            "SELECT column_name FROM information_schema.columns"
            " WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
            (schema, table),
        ).fetchall()
    ]
    key = [
        r[0]
        for r in pg.execute(
            "SELECT a.attname FROM pg_index i JOIN pg_attribute a"
            " ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)"
            " WHERE i.indrelid = %s::regclass AND i.indisprimary",
            (f"{schema}.{table}",),
        ).fetchall()
    ]
    pg_rows = pg.execute(
        sql.SQL("SELECT {} FROM {}").format(
            sql.SQL(", ").join(map(sql.Identifier, cols)), sql.Identifier(schema, table)
        )
    ).fetchall()
    quoted = ", ".join(f'"{c}"' for c in cols)
    duck_rows = duck.execute(f'SELECT {quoted} FROM mirror."{table}"').fetchall()

    def index(rows: list[tuple]) -> dict[tuple, tuple]:
        key_pos = [cols.index(k) for k in key]
        return {
            tuple(r[p] for p in key_pos): tuple(_norm(v) for v in r) for r in rows
        }

    src, dst = index(pg_rows), index(duck_rows)
    common = src.keys() & dst.keys()
    return TableDiff(
        table=f"{schema}.{table}",
        source_rows=len(pg_rows),
        sink_rows=len(duck_rows),
        missing_in_sink=len(src.keys() - dst.keys()),
        extra_in_sink=len(dst.keys() - src.keys()),
        value_mismatches=sum(1 for k in common if src[k] != dst[k]),
    )
