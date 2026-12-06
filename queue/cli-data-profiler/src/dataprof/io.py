"""Loading tabular files (CSV, TSV, Parquet) into pandas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SUPPORTED_SUFFIXES = {".csv", ".tsv", ".txt", ".parquet", ".pq"}


class UnsupportedFileError(ValueError):
    """Raised when the input file type is not supported."""


@dataclass(frozen=True)
class LoadedTable:
    """A loaded table plus metadata about how it was read."""

    df: pd.DataFrame
    path: Path
    file_format: str
    file_size_bytes: int
    total_rows: int
    sampled: bool


def detect_format(path: Path) -> str:
    """Return 'csv' or 'parquet' based on the file suffix."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFileError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}"
        )
    return "parquet" if suffix in {".parquet", ".pq"} else "csv"


def load_table(
    path: str | Path,
    sample_rows: int | None = None,
    seed: int = 42,
    sep: str | None = None,
) -> LoadedTable:
    """Load a CSV/Parquet file.

    All columns are read as raw values (CSV columns as strings) so that type inference
    happens in one place (:mod:`dataprof.inference`) instead of being split between
    pandas' parser and our code. If ``sample_rows`` is given and the table is larger,
    a reproducible random sample is profiled instead of the full table.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    fmt = detect_format(path)

    if fmt == "parquet":
        df = pd.read_parquet(path)
    else:
        if sep is None:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(
            path,
            sep=sep,
            dtype=str,
            keep_default_na=False,
            na_values=["", "NA", "N/A", "NaN", "nan", "null", "NULL", "None"],
        )

    total_rows = len(df)
    sampled = False
    if sample_rows is not None and total_rows > sample_rows:
        df = df.sample(n=sample_rows, random_state=seed).sort_index()
        sampled = True

    return LoadedTable(
        df=df.reset_index(drop=True),
        path=path,
        file_format=fmt,
        file_size_bytes=path.stat().st_size,
        total_rows=total_rows,
        sampled=sampled,
    )
