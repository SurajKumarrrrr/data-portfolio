"""Batch loader: stage a source extract, hash it, and load hubs, links and satellites.

Loading rules (insert-only, idempotent):
* Hubs / links: insert hash keys that do not exist yet.
* Satellites: per parent key keep the last row of the batch, and insert it only if its
  hashdiff differs from the latest version already in the vault (delta detection).
* A batch is one transaction: either every target is loaded or nothing is.
* Batches of one source must arrive in load-date order; re-loading the latest batch is a
  no-op, loading an older one is rejected (it would corrupt satellite history).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import duckdb
import pandas as pd

from datavault.hashing import sql_hash_key, sql_hashdiff, sql_normalize_key
from datavault.model import SOURCES_BY_NAME, Hub, Link, Satellite, Source

STAGE_TABLE = "_stage"


class OutOfOrderBatchError(RuntimeError):
    """Raised when a batch is older than the latest one loaded for the same source."""


@dataclass
class LoadResult:
    source: str
    load_dts: datetime
    rows_staged: int
    inserted: dict[str, int] = field(default_factory=dict)

    @property
    def total_inserted(self) -> int:
        return sum(self.inserted.values())


def staging_sql(source: Source) -> str:
    """SELECT that types the raw extract, normalises business keys and adds all hashes."""
    bk_cols = {hub.business_key for hub in source.hubs()}
    select: list[str] = []
    for name, typ in source.columns:
        if name in bk_cols:
            select.append(f"{sql_normalize_key(name)} AS {name}")
        else:
            select.append(f"CAST({name} AS {typ}) AS {name}")
    select.append("_seq")
    typed = ",\n    ".join(select)

    hashes: list[str] = []
    for hub in source.hubs():
        hashes.append(f"{sql_hash_key([hub.business_key])} AS {hub.hash_key}")
    for link in source.links():
        hashes.append(f"{sql_hash_key([h.business_key for h in link.hubs])} AS {link.hash_key}")
    for sat in source.satellites():
        hashes.append(f"{sql_hashdiff(sat.attribute_names)} AS hashdiff_{sat.name}")
    hash_list = ",\n  ".join(hashes)
    return (
        f"SELECT t.*,\n  {hash_list}\n"
        f"FROM (\n  SELECT\n    {typed}\n  FROM _raw\n) AS t"
    )


def hub_insert_sql(hub: Hub) -> str:
    return (
        f"INSERT INTO {hub.name} ({hub.hash_key}, {hub.business_key}, load_dts, record_source)\n"
        f"SELECT s.{hub.hash_key}, s.{hub.business_key}, ?, ?\n"
        f"FROM (SELECT DISTINCT {hub.hash_key}, {hub.business_key} FROM {STAGE_TABLE}) AS s\n"
        f"WHERE NOT EXISTS (SELECT 1 FROM {hub.name} AS h "
        f"WHERE h.{hub.hash_key} = s.{hub.hash_key})"
    )


def link_insert_sql(link: Link) -> str:
    hub_hks = [h.hash_key for h in link.hubs]
    cols = ", ".join([link.hash_key, *hub_hks])
    return (
        f"INSERT INTO {link.name} ({cols}, load_dts, record_source)\n"
        f"SELECT {', '.join('s.' + c for c in [link.hash_key, *hub_hks])}, ?, ?\n"
        f"FROM (SELECT DISTINCT {cols} FROM {STAGE_TABLE}) AS s\n"
        f"WHERE NOT EXISTS (SELECT 1 FROM {link.name} AS l "
        f"WHERE l.{link.hash_key} = s.{link.hash_key})"
    )


def satellite_insert_sql(sat: Satellite) -> str:
    pk = sat.parent_hash_key
    attrs = sat.attribute_names
    attr_list = ", ".join(attrs)
    src_attrs = ", ".join(f"src.{a}" for a in attrs)
    return (
        f"INSERT INTO {sat.name} ({pk}, load_dts, hashdiff, {attr_list}, record_source)\n"
        "WITH src AS (\n"
        f"  SELECT {pk}, hashdiff_{sat.name} AS hashdiff, {attr_list},\n"
        f"         row_number() OVER (PARTITION BY {pk} ORDER BY _seq DESC) AS rn\n"
        f"  FROM {STAGE_TABLE}\n"
        "), latest AS (\n"
        f"  SELECT {pk}, hashdiff FROM {sat.name}\n"
        f"  QUALIFY row_number() OVER (PARTITION BY {pk} ORDER BY load_dts DESC) = 1\n"
        ")\n"
        f"SELECT src.{pk}, ?, src.hashdiff, {src_attrs}, ?\n"
        f"FROM src LEFT JOIN latest ON latest.{pk} = src.{pk}\n"
        "WHERE src.rn = 1 AND (latest.hashdiff IS NULL OR latest.hashdiff <> src.hashdiff)"
    )


def _latest_load(con: duckdb.DuckDBPyConnection, source: str) -> datetime | None:
    sql = "SELECT max(load_dts) FROM load_audit WHERE source = ?"
    return con.execute(sql, [source]).fetchall()[0][0]


def load_batch(
    con: duckdb.DuckDBPyConnection,
    source_name: str,
    frame: pd.DataFrame,
    load_dts: datetime,
) -> LoadResult:
    """Load one extract of ``source_name`` into the raw vault in a single transaction."""
    source = SOURCES_BY_NAME[source_name]
    latest = _latest_load(con, source_name)
    if latest is not None and load_dts < latest:
        raise OutOfOrderBatchError(
            f"{source_name}: batch {load_dts} is older than latest loaded batch {latest}"
        )
    missing = sorted(source.column_names - set(frame.columns))
    if missing:
        raise ValueError(f"{source_name}: extract is missing columns {missing}")

    raw = frame[[name for name, _ in source.columns]].copy()
    raw["_seq"] = range(len(raw))
    result = LoadResult(source_name, load_dts, len(raw))
    params = [load_dts, source.record_source]

    con.register("_raw", raw)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE {STAGE_TABLE} AS {staging_sql(source)}")
        statements: list[tuple[str, str]] = []
        statements += [(h.name, hub_insert_sql(h)) for h in source.hubs()]
        statements += [(lk.name, link_insert_sql(lk)) for lk in source.links()]
        statements += [(s.name, satellite_insert_sql(s)) for s in source.satellites()]
        for target, sql in statements:
            inserted = int(con.execute(sql, params).fetchall()[0][0])
            result.inserted[target] = inserted
            con.execute(
                "INSERT INTO load_audit (source, load_dts, target, rows_staged, rows_inserted) "
                "VALUES (?, ?, ?, ?, ?)",
                [source_name, load_dts, target, len(raw), inserted],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("_raw")
    return result
