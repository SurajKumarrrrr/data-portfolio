"""Timing harness: warm-up runs, repeated measurements, median/min, validation."""

from __future__ import annotations

import gc
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any

from pdbench.data import DatasetPaths
from pdbench.registry import ENGINES, TASKS, get_task, task_function, to_pandas
from pdbench.validate import compare

REFERENCE_ENGINE = "pandas"


@dataclass(frozen=True)
class Measurement:
    """Timing summary of one (engine, task, size) combination."""

    engine: str
    task: str
    rows: int
    repeats: int
    median_s: float
    min_s: float
    max_s: float
    valid: bool
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def time_callable(fn: Callable[[], Any], repeats: int, warmup: int = 1,
                  clock: Callable[[], float] = time.perf_counter) -> tuple[list[float], Any]:
    """Run ``fn`` ``warmup`` times untimed, then ``repeats`` times timed.

    Garbage collection is forced before and disabled during each timed run so a
    random GC pause does not land inside one engine's measurement.
    Returns the list of wall-clock durations and the last result.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    result: Any = None
    for _ in range(warmup):
        result = fn()
    timings: list[float] = []
    for _ in range(repeats):
        gc.collect()
        gc.disable()
        try:
            start = clock()
            result = fn()
            timings.append(clock() - start)
        finally:
            gc.enable()
    return timings, result


def run_benchmark(paths: DatasetPaths, repeats: int = 5, warmup: int = 1,
                  engines: Iterable[str] | None = None,
                  tasks: Iterable[str] | None = None) -> list[Measurement]:
    """Benchmark every engine on every task for one dataset size.

    The pandas result is used as the reference; every other engine's output is
    validated against it, and the measurement is flagged ``valid=False`` on mismatch.
    """
    engine_names = list(engines) if engines is not None else list(ENGINES)
    # The reference engine runs first so its output exists before others are compared.
    engine_names.sort(key=lambda name: name != REFERENCE_ENGINE)
    task_names = list(tasks) if tasks is not None else [t.name for t in TASKS]
    measurements: list[Measurement] = []
    for task_name in task_names:
        task = get_task(task_name)
        reference = None
        if REFERENCE_ENGINE not in engine_names:
            reference = to_pandas(REFERENCE_ENGINE,
                                  task_function(REFERENCE_ENGINE, task_name)(paths))
        for engine in engine_names:
            fn = task_function(engine, task_name)
            timings, result = time_callable(lambda fn=fn: fn(paths), repeats, warmup)
            frame = to_pandas(engine, result)
            note = ""
            if engine == REFERENCE_ENGINE:
                reference = frame
            else:
                note = compare(reference, frame, task) or ""
            measurements.append(
                Measurement(
                    engine=engine, task=task_name, rows=paths.n_orders, repeats=repeats,
                    median_s=statistics.median(timings), min_s=min(timings),
                    max_s=max(timings), valid=note == "", note=note,
                )
            )
    return measurements
