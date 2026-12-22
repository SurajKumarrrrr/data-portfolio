"""Small, honest timing harness: warm-up runs, repeated measurements, median + spread."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import duckdb


@dataclass(frozen=True)
class Timing:
    median_ms: float
    min_ms: float
    max_ms: float
    runs: int


def measure(fn: Callable[[], object], repeats: int = 5, warmup: int = 1) -> Timing:
    """Time ``fn`` ``repeats`` times after ``warmup`` untimed calls."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return Timing(
        median_ms=round(statistics.median(samples), 2),
        min_ms=round(min(samples), 2),
        max_ms=round(max(samples), 2),
        runs=repeats,
    )


def time_query(
    con: duckdb.DuckDBPyConnection, sql: str, repeats: int = 5, warmup: int = 1
) -> tuple[Timing, list[tuple]]:
    """Time a query (including fetching its result) and return the timing and the result."""
    result: list[tuple] = []

    def run() -> None:
        nonlocal result
        result = con.execute(sql).fetchall()

    return measure(run, repeats=repeats, warmup=warmup), result


def result_fingerprint(rows: list[tuple], ndigits: int = 2) -> str:
    """Order-insensitive, float-rounded representation for comparing results across layouts."""
    norm = [
        tuple(round(v, ndigits) if isinstance(v, float) else v for v in row) for row in rows
    ]
    return repr(sorted(norm, key=repr))
