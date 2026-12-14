"""Instrumentation: wrap any pipeline step to record run metadata.

Example::

    with track_run(store, "orders_daily") as run:
        df = extract()
        load(df)
        run.rows_written = len(df)
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

from pipeobs.models import RunStatus
from pipeobs.store import MetadataStore


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class RunHandle:
    run_id: str
    pipeline: str
    rows_written: int | None = None


@contextmanager
def track_run(
    store: MetadataStore,
    pipeline: str,
    clock: Callable[[], datetime] = utcnow,
) -> Iterator[RunHandle]:
    """Record start/finish/status of a run. Exceptions are recorded and re-raised."""
    handle = RunHandle(run_id=store.start_run(pipeline, clock()), pipeline=pipeline)
    try:
        yield handle
    except BaseException as exc:
        store.finish_run(
            handle.run_id,
            clock(),
            RunStatus.FAILED,
            rows_written=handle.rows_written,
            error=f"{type(exc).__name__}: {exc}"[:500],
        )
        raise
    store.finish_run(handle.run_id, clock(), RunStatus.SUCCESS, rows_written=handle.rows_written)
