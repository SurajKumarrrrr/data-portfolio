"""Silver layer: parse, validate, deduplicate and MERGE (upsert) into a clean orders table.

* Invalid rows go to a quarantine Delta table together with the reason.
* Within a batch the latest event per ``order_id`` wins.
* The MERGE only overwrites a row when the incoming event is newer than the stored one,
  so late or replayed events cannot roll an order back to an older status.
* New optional columns (``coupon_code``, ``discount_pct``) are added to the table schema
  the first time they show up (``merge_schema=True``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from lakehouse.config import VALID_STATUSES

# Columns every event must have, with their target Arrow type.
REQUIRED_FIELDS: dict[str, pa.DataType] = {
    "order_id": pa.string(),
    "customer_id": pa.string(),
    "category": pa.string(),
    "country": pa.string(),
    "quantity": pa.int32(),
    "unit_price": pa.float64(),
    "status": pa.string(),
    "order_ts": pa.timestamp("us", tz="UTC"),
    "event_ts": pa.timestamp("us", tz="UTC"),
}
# Optional columns introduced later by the producer (schema evolution).
OPTIONAL_FIELDS: dict[str, pa.DataType] = {
    "coupon_code": pa.string(),
    "discount_pct": pa.float64(),
}
LINEAGE_FIELDS: dict[str, pa.DataType] = {
    "_source_file": pa.string(),
    "_batch_date": pa.date32(),
}

QUARANTINE_SCHEMA = pa.schema(
    [
        ("raw", pa.string()),
        ("reason", pa.string()),
        ("_source_file", pa.string()),
        ("_line_no", pa.int32()),
        ("_batch_date", pa.date32()),
    ]
)


@dataclass
class SilverStats:
    input_rows: int = 0
    malformed: int = 0
    invalid: int = 0
    duplicates_in_batch: int = 0
    inserted: int = 0
    updated: int = 0
    skipped_stale: int = 0
    schema_evolved: bool = False


def _validate(record: dict) -> str | None:
    """Return a rejection reason, or None if the record is valid."""
    missing = [k for k in REQUIRED_FIELDS if record.get(k) in (None, "")]
    if missing:
        return "missing:" + ",".join(missing)
    if record["status"] not in VALID_STATUSES:
        return "unknown_status"
    try:
        qty = int(record["quantity"])
        price = float(record["unit_price"])
    except (TypeError, ValueError):
        return "non_numeric"
    if qty <= 0:
        return "non_positive_quantity"
    if price <= 0:
        return "non_positive_price"
    disc = record.get("discount_pct")
    if disc is not None and not 0.0 <= float(disc) < 1.0:
        return "discount_out_of_range"
    return None


def parse_bronze(bronze: pa.Table) -> tuple[pd.DataFrame, pd.DataFrame, SilverStats]:
    """Split a bronze batch into (valid records, quarantined records, stats)."""
    stats = SilverStats(input_rows=bronze.num_rows)
    good: list[dict] = []
    bad: list[dict] = []
    for row in bronze.to_pylist():
        meta = {
            "_source_file": row["_source_file"],
            "_batch_date": row["_batch_date"],
        }
        try:
            record = json.loads(row["raw"])
            if not isinstance(record, dict):
                raise ValueError("not an object")
        except ValueError:
            stats.malformed += 1
            bad.append({"raw": row["raw"], "reason": "malformed_json",
                        "_line_no": row["_line_no"], **meta})
            continue
        reason = _validate(record)
        if reason:
            stats.invalid += 1
            bad.append({"raw": row["raw"], "reason": reason, "_line_no": row["_line_no"], **meta})
            continue
        known = {k: record.get(k) for k in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS) if k in record}
        good.append({**known, **meta})
    return pd.DataFrame(good), pd.DataFrame(bad, columns=QUARANTINE_SCHEMA.names), stats


def to_typed_arrow(df: pd.DataFrame) -> pa.Table:
    """Cast parsed records to the silver schema; optional columns only if present."""
    fields = dict(REQUIRED_FIELDS)
    fields.update({k: v for k, v in OPTIONAL_FIELDS.items() if k in df.columns})
    fields.update(LINEAGE_FIELDS)
    out = df.copy()
    for col in ("order_ts", "event_ts"):
        out[col] = pd.to_datetime(out[col], utc=True)
    out["quantity"] = out["quantity"].astype("int64")
    out["unit_price"] = out["unit_price"].astype("float64")
    if "discount_pct" in out.columns:
        out["discount_pct"] = out["discount_pct"].astype("float64")
    schema = pa.schema([pa.field(k, v) for k, v in fields.items()])
    return pa.Table.from_pandas(out[list(fields)], schema=schema, preserve_index=False)


def dedupe_latest(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep the latest event per order_id. Returns (deduped frame, rows dropped)."""
    if df.empty:
        return df, 0
    ordered = df.assign(_ts=pd.to_datetime(df["event_ts"], utc=True)).sort_values(
        ["order_id", "_ts"], kind="stable"
    )
    latest = ordered.drop_duplicates("order_id", keep="last").drop(columns="_ts")
    return latest.reset_index(drop=True), len(df) - len(latest)


def merge_into_silver(source: pa.Table, table_path: Path) -> tuple[int, int, int, bool]:
    """Upsert ``source`` into silver. Returns (inserted, updated, skipped_stale, schema_evolved)."""
    if not DeltaTable.is_deltatable(str(table_path)):
        write_deltalake(
            table_path,
            source,
            mode="error",
            configuration={"delta.enableChangeDataFeed": "true"},
        )
        return source.num_rows, 0, 0, False

    dt = DeltaTable(table_path)
    existing_cols = {f.name for f in dt.schema().fields}
    evolved = bool(set(source.column_names) - existing_cols)
    metrics = (
        dt.merge(
            source,
            predicate="t.order_id = s.order_id",
            source_alias="s",
            target_alias="t",
            merge_schema=evolved,
        )
        .when_matched_update_all(predicate="s.event_ts > t.event_ts")
        .when_not_matched_insert_all()
        .execute()
    )
    inserted = int(metrics.get("num_target_rows_inserted", 0))
    updated = int(metrics.get("num_target_rows_updated", 0))
    skipped = source.num_rows - inserted - updated
    return inserted, updated, skipped, evolved


def write_quarantine(bad: pd.DataFrame, table_path: Path) -> None:
    if bad.empty:
        return
    tbl = pa.Table.from_pandas(bad[QUARANTINE_SCHEMA.names], schema=QUARANTINE_SCHEMA,
                               preserve_index=False)
    write_deltalake(table_path, tbl, mode="append")


def process_batch(bronze: pa.Table, silver_path: Path, quarantine_path: Path) -> SilverStats:
    """Full silver step for one bronze batch."""
    good, bad, stats = parse_bronze(bronze)
    write_quarantine(bad, quarantine_path)
    if good.empty:
        return stats
    latest, dupes = dedupe_latest(good)
    stats.duplicates_in_batch = dupes
    inserted, updated, skipped, evolved = merge_into_silver(to_typed_arrow(latest), silver_path)
    stats.inserted, stats.updated, stats.skipped_stale = inserted, updated, skipped
    stats.schema_evolved = evolved
    return stats
