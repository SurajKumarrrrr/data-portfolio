"""Cross-engine correctness check: a fast wrong answer is not a benchmark result."""

from __future__ import annotations

import pandas as pd

from pdbench.registry import Task


def normalize(df: pd.DataFrame, task: Task) -> pd.DataFrame:
    """Bring an engine result into a canonical, comparable shape.

    Dtypes differ legitimately between engines (uint32 vs int64, Arrow strings vs
    object, date vs datetime), so we compare values, not dtypes.
    """
    out = df.reset_index(drop=True).copy()
    for col in task.date_columns:
        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            out[col] = out[col].astype(str)
        elif pd.api.types.is_integer_dtype(out[col]):
            out[col] = out[col].astype("int64")
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype("float64")
    return out


def compare(reference: pd.DataFrame, candidate: pd.DataFrame, task: Task,
            rtol: float = 1e-6) -> str | None:
    """Return ``None`` if equal, otherwise a short human-readable reason."""
    ref, cand = normalize(reference, task), normalize(candidate, task)
    if list(ref.columns) != list(cand.columns):
        return f"columns differ: {list(ref.columns)} vs {list(cand.columns)}"
    if len(ref) != len(cand):
        return f"row count differs: {len(ref)} vs {len(cand)}"
    try:
        pd.testing.assert_frame_equal(ref, cand, check_dtype=False, rtol=rtol)
    except AssertionError as exc:
        return str(exc).splitlines()[0]
    return None
