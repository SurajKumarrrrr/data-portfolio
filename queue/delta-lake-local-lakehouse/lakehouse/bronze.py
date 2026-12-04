"""Bronze layer: land raw lines unchanged, append-only, with ingestion metadata.

Bronze stores every line as text. Nothing is parsed or dropped here, so a bug in the
silver logic can always be fixed and replayed from bronze.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
from deltalake import CommitProperties, DeltaTable, write_deltalake

BRONZE_SCHEMA = pa.schema(
    [
        pa.field("raw", pa.string(), nullable=False),
        pa.field("_line_no", pa.int32(), nullable=False),
        pa.field("_source_file", pa.string(), nullable=False),
        pa.field("_batch_date", pa.date32(), nullable=False),
        pa.field("_ingested_at", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)


def batch_date_from_filename(path: Path) -> date:
    """``orders_2026-11-03.jsonl`` -> ``date(2026, 11, 3)``."""
    return date.fromisoformat(path.stem.split("_", 1)[1])


def already_ingested(table_path: Path, source_file: str) -> bool:
    """True if ``source_file`` is already in the bronze table (idempotency check)."""
    if not DeltaTable.is_deltatable(str(table_path)):
        return False
    dataset = DeltaTable(table_path).to_pyarrow_dataset()
    hits = dataset.to_table(
        columns=["_source_file"], filter=pc.field("_source_file") == source_file
    )
    return hits.num_rows > 0


def ingest_file(path: Path, table_path: Path, now: datetime | None = None) -> int:
    """Append one landing file to bronze. Returns rows written (0 if it was already ingested)."""
    if already_ingested(table_path, path.name):
        return 0
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ingested_at = now or datetime.now(UTC)
    batch = pa.table(
        {
            "raw": lines,
            "_line_no": list(range(1, len(lines) + 1)),
            "_source_file": [path.name] * len(lines),
            "_batch_date": [batch_date_from_filename(path)] * len(lines),
            "_ingested_at": [ingested_at] * len(lines),
        },
        schema=BRONZE_SCHEMA,
    )
    write_deltalake(
        table_path,
        batch,
        mode="append",
        partition_by=["_batch_date"],
        commit_properties=CommitProperties(custom_metadata={"source_file": path.name}),
    )
    return batch.num_rows


def read_batch(table_path: Path, batch_date: date) -> pa.Table:
    """Read one day's partition from bronze (partition pruning via the filter)."""
    dataset = DeltaTable(table_path).to_pyarrow_dataset()
    return dataset.to_table(filter=pc.field("_batch_date") == pa.scalar(batch_date, pa.date32()))
