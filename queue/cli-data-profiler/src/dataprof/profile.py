"""Column- and table-level statistics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dataprof.inference import SemanticType, infer_type, to_boolean, to_datetime, to_numeric
from dataprof.io import LoadedTable


@dataclass
class ColumnProfile:
    """Statistics for a single column. ``details`` depends on the semantic type."""

    name: str
    semantic_type: SemanticType
    storage_dtype: str
    count: int
    missing: int
    missing_pct: float
    unique: int
    unique_pct: float
    details: dict[str, Any] = field(default_factory=dict)
    histogram: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TableProfile:
    """Profile of an entire table."""

    source: str
    file_format: str
    file_size_bytes: int
    total_rows: int
    profiled_rows: int
    sampled: bool
    n_columns: int
    duplicate_rows: int
    duplicate_rows_pct: float
    missing_cells: int
    missing_cells_pct: float
    memory_bytes: int
    type_counts: dict[str, int]
    columns: list[ColumnProfile]
    alerts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        data = asdict(self)
        for col in data["columns"]:
            col["semantic_type"] = SemanticType(col["semantic_type"]).value
        return data


def _r(x: float | None, nd: int = 4) -> float | None:
    """Round floats and convert NaN/inf to None for clean JSON."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return round(x, nd)


def _top_values(s: pd.Series, k: int = 10) -> list[dict[str, Any]]:
    counts = s.dropna().astype(str).value_counts().head(k)
    total = len(s)
    return [
        {"value": v, "count": int(c), "pct": _r(100 * c / total, 2)}
        for v, c in counts.items()
    ]


def numeric_details(values: pd.Series, bins: int = 20) -> tuple[dict, list]:
    """Descriptive stats, IQR outliers and an equal-width histogram."""
    v = values.dropna().astype(float)
    if v.empty:
        return {}, []
    q1, median, q3 = (float(x) for x in v.quantile([0.25, 0.5, 0.75]))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_outliers = int(((v < lo) | (v > hi)).sum())
    details = {
        "mean": _r(v.mean()),
        "std": _r(v.std(ddof=1)) if len(v) > 1 else None,
        "min": _r(v.min()),
        "p05": _r(v.quantile(0.05)),
        "p25": _r(q1),
        "median": _r(median),
        "p75": _r(q3),
        "p95": _r(v.quantile(0.95)),
        "max": _r(v.max()),
        "skewness": _r(v.skew()) if len(v) > 2 else None,
        "zeros": int((v == 0).sum()),
        "zeros_pct": _r(100 * (v == 0).mean(), 2),
        "negatives": int((v < 0).sum()),
        "iqr_outliers": n_outliers,
        "iqr_outliers_pct": _r(100 * n_outliers / len(v), 2),
    }
    counts, edges = np.histogram(v, bins=bins if v.nunique() > 1 else 1)
    hist = [
        {"left": _r(edges[i]), "right": _r(edges[i + 1]), "count": int(c)}
        for i, c in enumerate(counts)
    ]
    return details, hist


def datetime_details(values: pd.Series) -> tuple[dict, list]:
    """Range, span and counts per month (or per day for short spans)."""
    v = values.dropna()
    if v.empty:
        return {}, []
    span = v.max() - v.min()
    freq = "D" if span <= pd.Timedelta(days=62) else "M"
    period = v.dt.to_period(freq)
    counts = period.value_counts().sort_index()
    full = pd.period_range(counts.index.min(), counts.index.max(), freq=freq)
    counts = counts.reindex(full, fill_value=0)
    details = {
        "min": str(v.min()),
        "max": str(v.max()),
        "span_days": _r(span / pd.Timedelta(days=1), 2),
        "bucket": "day" if freq == "D" else "month",
        "empty_buckets": int((counts == 0).sum()),
        "weekend_pct": _r(100 * (v.dt.dayofweek >= 5).mean(), 2),
    }
    hist = [{"label": str(p), "count": int(c)} for p, c in counts.items()]
    return details, hist


def text_details(values: pd.Series) -> dict:
    """String length statistics plus whitespace/casing hygiene counts."""
    v = values.dropna().astype(str)
    if v.empty:
        return {}
    lengths = v.str.len()
    stripped = v.str.strip()
    case_variants = int(v.nunique() - v.str.strip().str.lower().nunique())
    return {
        "min_length": int(lengths.min()),
        "mean_length": _r(lengths.mean(), 2),
        "max_length": int(lengths.max()),
        "leading_trailing_whitespace": int((stripped != v).sum()),
        "case_or_whitespace_variants": case_variants,
    }


def profile_column(s: pd.Series, bins: int = 20, top_k: int = 10) -> ColumnProfile:
    """Compute a :class:`ColumnProfile` for one column."""
    n = len(s)
    missing = int(s.isna().sum())
    non_null = n - missing
    unique = int(s.nunique(dropna=True))
    stype = infer_type(s)

    details: dict[str, Any] = {}
    hist: list[dict[str, Any]] = []

    if stype is SemanticType.NUMERIC:
        details, hist = numeric_details(to_numeric(s), bins=bins)
        unparsed = int(to_numeric(s).isna().sum()) - missing
        details["unparseable"] = max(unparsed, 0)
    elif stype is SemanticType.DATETIME:
        parsed = to_datetime(s)
        details, hist = datetime_details(parsed)
        details["unparseable"] = max(int(parsed.isna().sum()) - missing, 0)
    elif stype is SemanticType.BOOLEAN:
        b = to_boolean(s).dropna()
        details = {
            "true": int(b.sum()),
            "false": int((~b).sum()),
            "true_pct": _r(100 * b.mean(), 2) if len(b) else None,
        }
        hist = [{"label": "true", "count": details["true"]},
                {"label": "false", "count": details["false"]}]
    elif stype in (SemanticType.CATEGORICAL, SemanticType.TEXT, SemanticType.IDENTIFIER):
        details = text_details(s)
        top = _top_values(s, top_k)
        details["top_values"] = top
        if stype is SemanticType.CATEGORICAL:
            hist = [{"label": t["value"], "count": t["count"]} for t in top]

    return ColumnProfile(
        name=str(s.name),
        semantic_type=stype,
        storage_dtype=str(s.dtype),
        count=non_null,
        missing=missing,
        missing_pct=_r(100 * missing / n, 2) if n else 0.0,
        unique=unique,
        unique_pct=_r(100 * unique / non_null, 2) if non_null else 0.0,
        details=details,
        histogram=hist,
    )


def profile_table(table: LoadedTable, bins: int = 20, top_k: int = 10) -> TableProfile:
    """Profile every column of a loaded table and compute table-level metrics."""
    df = table.df
    columns = [profile_column(df[c], bins=bins, top_k=top_k) for c in df.columns]
    n_rows, n_cols = df.shape
    dupes = int(df.duplicated().sum()) if n_rows else 0
    missing_cells = int(df.isna().sum().sum())
    total_cells = n_rows * n_cols
    type_counts: dict[str, int] = {}
    for c in columns:
        type_counts[c.semantic_type.value] = type_counts.get(c.semantic_type.value, 0) + 1

    return TableProfile(
        source=table.path.name,
        file_format=table.file_format,
        file_size_bytes=table.file_size_bytes,
        total_rows=table.total_rows,
        profiled_rows=n_rows,
        sampled=table.sampled,
        n_columns=n_cols,
        duplicate_rows=dupes,
        duplicate_rows_pct=_r(100 * dupes / n_rows, 2) if n_rows else 0.0,
        missing_cells=missing_cells,
        missing_cells_pct=_r(100 * missing_cells / total_cells, 2) if total_cells else 0.0,
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        type_counts=dict(sorted(type_counts.items())),
        columns=columns,
    )
