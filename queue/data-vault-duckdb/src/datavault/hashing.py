"""Hash key and hashdiff conventions, in Python and as SQL expressions.

The SQL expressions are what the loader actually runs. The Python functions are the
reference implementation: tests assert both produce identical hashes, so another system
(Spark, a dbt model, a downstream service) can compute the same keys independently.

Conventions (Data Vault 2.0 style):
* Business keys are normalised as ``UPPER(TRIM(value))``. Empty or NULL keys become the
  "unknown member" ``-1`` so they still get a stable hash key instead of being dropped.
* Composite keys are joined with ``||`` before hashing (a delimiter avoids collisions like
  ``("AB", "C")`` vs ``("A", "BC")``).
* Hashdiffs keep the case of attributes (an e-mail changing case is a change) but trim them,
  and map NULL to an empty string.
* MD5 hex is used: 32 characters, fast, and collision risk is negligible at this scale.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

UNKNOWN_KEY = "-1"
DELIMITER = "||"


def normalize_key(value: object) -> str:
    """Normalise a single business-key component."""
    if value is None:
        return UNKNOWN_KEY
    text = str(value).strip().upper()
    return text if text else UNKNOWN_KEY


def hash_key(*values: object) -> str:
    """MD5 hash key over one or more (already raw) business-key components."""
    joined = DELIMITER.join(normalize_key(v) for v in values)
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


def hashdiff(*values: object) -> str:
    """MD5 over the descriptive attributes of a satellite row (string inputs)."""
    parts = ("" if v is None else str(v).strip() for v in values)
    return hashlib.md5(DELIMITER.join(parts).encode("utf-8")).hexdigest()


def sql_normalize_key(column: str) -> str:
    """SQL expression equivalent to :func:`normalize_key`."""
    return f"coalesce(nullif(upper(trim(CAST({column} AS VARCHAR))), ''), '{UNKNOWN_KEY}')"


def sql_hash_key(normalized_columns: Iterable[str]) -> str:
    """SQL hash key over columns that are already normalised business keys."""
    cols = ", ".join(normalized_columns)
    return f"md5(concat_ws('{DELIMITER}', {cols}))"


def sql_hashdiff(columns: Iterable[str]) -> str:
    """SQL expression equivalent to :func:`hashdiff` (typed columns are cast to VARCHAR)."""
    parts = ", ".join(f"coalesce(trim(CAST({c} AS VARCHAR)), '')" for c in columns)
    return f"md5(concat_ws('{DELIMITER}', {parts}))"
