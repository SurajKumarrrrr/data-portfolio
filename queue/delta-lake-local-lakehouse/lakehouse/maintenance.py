"""Table maintenance and Delta features: time travel, history, change feed, compaction, vacuum."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from deltalake import DeltaTable

from lakehouse.config import read_df


def status_counts(table_path: Path, version: int | None = None) -> dict[str, int]:
    """Order count per status, optionally at an older table version (time travel)."""
    df = read_df(table_path, version, columns=["status"])
    return {k: int(v) for k, v in df["status"].value_counts().sort_index().items()}


def history_frame(table_path: Path) -> pd.DataFrame:
    """Commit history as a small DataFrame (oldest first)."""
    rows = [
        {
            "version": h.get("version"),
            "operation": h.get("operation"),
            "rows_inserted": (h.get("operationMetrics") or {}).get("num_target_rows_inserted"),
            "rows_updated": (h.get("operationMetrics") or {}).get("num_target_rows_updated"),
        }
        for h in DeltaTable(table_path).history()
    ]
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True)


def order_as_of(table_path: Path, order_id: str, version: int) -> dict | None:
    """Look up one order at a given version, e.g. to answer 'what did we know on day 2?'."""
    df = read_df(table_path, version)
    hit = df[df["order_id"] == order_id]
    return None if hit.empty else hit.iloc[0].to_dict()


def change_feed_summary(table_path: Path, starting_version: int) -> dict[str, int]:
    """Count change-data-feed rows by change type since ``starting_version``."""
    reader = DeltaTable(table_path).load_cdf(starting_version=starting_version)
    changes = reader.read_all().column("_change_type").to_pylist()
    return {k: changes.count(k) for k in sorted(set(changes))}


def file_count(table_path: Path) -> int:
    return len(DeltaTable(table_path).file_uris())


def compact_and_vacuum(table_path: Path) -> dict[str, int]:
    """Bin-pack small files, then physically remove files no longer referenced.

    Retention is set to 0 hours for the demo so the effect is visible immediately. In
    production keep the default (7 days) so concurrent readers and time travel keep working.
    """
    dt = DeltaTable(table_path)
    files_before = len(dt.file_uris())
    metrics = dt.optimize.compact()
    dt = DeltaTable(table_path)
    removed = dt.vacuum(retention_hours=0, enforce_retention_duration=False, dry_run=False)
    return {
        "files_before": files_before,
        "files_after": len(DeltaTable(table_path).file_uris()),
        "files_added_by_optimize": int(metrics.get("numFilesAdded", 0)),
        "files_removed_by_optimize": int(metrics.get("numFilesRemoved", 0)),
        "files_deleted_by_vacuum": len(removed),
    }
