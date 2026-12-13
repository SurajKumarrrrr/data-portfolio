"""SCD Type 2 dimension loader on DuckDB."""

from scd2.loader import (
    LoadResult,
    OutOfOrderSnapshotError,
    SCD2Loader,
    SnapshotValidationError,
    as_of,
    history,
)

__all__ = [
    "LoadResult",
    "OutOfOrderSnapshotError",
    "SCD2Loader",
    "SnapshotValidationError",
    "as_of",
    "history",
]
