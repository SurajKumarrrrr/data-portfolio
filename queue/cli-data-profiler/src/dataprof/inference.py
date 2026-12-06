"""Semantic type inference for columns.

pandas dtypes say how values are *stored*; for profiling we care what a column *means*.
A column of strings like "2024-01-03" is a date, "0"/"1" with two values is a boolean,
and a unique integer per row is most likely an identifier.
"""

from __future__ import annotations

import warnings
from enum import StrEnum

import pandas as pd

BOOL_TOKENS = {
    "true", "false", "yes", "no", "y", "n", "t", "f", "1", "0", "ja", "nein",
}
TRUE_TOKENS = {"true", "yes", "y", "t", "1", "ja"}


class SemanticType(StrEnum):
    """The semantic type assigned to a column."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    TEXT = "text"
    IDENTIFIER = "identifier"
    EMPTY = "empty"


def _parse_ratio(parsed: pd.Series, original: pd.Series) -> float:
    """Share of non-null originals that survived parsing."""
    n = original.notna().sum()
    return float(parsed.notna().sum() / n) if n else 0.0


def to_numeric(s: pd.Series) -> pd.Series:
    """Parse a series to float, accepting a decimal comma ("3,5") as fallback."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    as_str = s.astype("string").str.strip()
    parsed = pd.to_numeric(as_str, errors="coerce")
    if _parse_ratio(parsed, s) < 0.95:
        alt = pd.to_numeric(as_str.str.replace(",", ".", regex=False), errors="coerce")
        if alt.notna().sum() > parsed.notna().sum():
            parsed = alt
    return parsed.astype(float)


def to_datetime(s: pd.Series) -> pd.Series:
    """Parse a series to datetimes (naive), returning NaT for unparseable values."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = pd.to_datetime(s.astype("string"), errors="coerce", format="mixed")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_convert(None)
    return out


def to_boolean(s: pd.Series) -> pd.Series:
    """Map boolean-like tokens to True/False (nullable)."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")
    lowered = s.astype("string").str.strip().str.lower()
    return lowered.map(lambda v: pd.NA if pd.isna(v) else v in TRUE_TOKENS).astype("boolean")


def infer_type(
    s: pd.Series,
    categorical_max_unique: int = 50,
    categorical_max_ratio: float = 0.5,
    parse_threshold: float = 0.95,
) -> SemanticType:
    """Infer the semantic type of a single column.

    Order matters: boolean before numeric (so 0/1 flags are booleans), numeric before
    datetime (so plain integers are not read as Unix timestamps), and identifier checks
    only after we know a column is integer-like or string-like.
    """
    non_null = s.dropna()
    n = len(non_null)
    if n == 0:
        return SemanticType.EMPTY

    n_unique = non_null.nunique()
    unique_ratio = n_unique / n

    if pd.api.types.is_bool_dtype(s):
        return SemanticType.BOOLEAN
    lowered = set(non_null.astype(str).str.strip().str.lower().unique())
    if n_unique <= 2 and lowered <= BOOL_TOKENS:
        return SemanticType.BOOLEAN

    if pd.api.types.is_datetime64_any_dtype(s):
        return SemanticType.DATETIME

    numeric = to_numeric(non_null)
    if _parse_ratio(numeric, non_null) >= parse_threshold:
        values = numeric.dropna()
        is_integer = bool((values == values.round()).all())
        if is_integer and unique_ratio == 1.0 and n >= 20 and _is_name_like_id(s.name):
            return SemanticType.IDENTIFIER
        return SemanticType.NUMERIC

    as_str = non_null.astype(str)
    if as_str.str.contains(r"\d", regex=True).mean() >= parse_threshold:
        dates = to_datetime(non_null)
        if _parse_ratio(dates, non_null) >= parse_threshold:
            return SemanticType.DATETIME

    looks_unique = unique_ratio == 1.0 and n >= 20 and as_str.str.len().max() <= 64
    if looks_unique and (_is_name_like_id(s.name) or not as_str.str.contains(" ").any()):
        return SemanticType.IDENTIFIER

    few_values = n_unique <= categorical_max_unique or unique_ratio <= categorical_max_ratio
    if few_values and as_str.str.len().mean() <= 40:
        return SemanticType.CATEGORICAL

    return SemanticType.TEXT


def _is_name_like_id(name: object) -> bool:
    """Heuristic: column names such as 'id', 'customer_id', 'order_key', 'uuid'."""
    if not isinstance(name, str):
        return False
    lowered = name.lower()
    return (
        lowered in {"id", "uuid", "key", "pk"}
        or lowered.endswith(("_id", "id", "_key", "_uuid"))
    )
