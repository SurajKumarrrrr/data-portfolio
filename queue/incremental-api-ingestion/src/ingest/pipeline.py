"""Incremental ingestion run: watermark + lookback, checkpoint per page, idempotent sink."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import timedelta

from ingest.http_client import ApiClient
from ingest.pagination import iter_pages
from ingest.sink import DuckDBSink, UpsertCounts
from ingest.state import Checkpoint, StateStore
from ingest.timeutil import format_ts, parse_ts

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    mode: str  # "full" | "incremental" | "resumed"
    since: str | None
    new_watermark: str | None
    pages: int
    fetched: int
    inserted: int
    updated: int
    unchanged: int
    retries: int
    duration_s: float


def _max_ts(a: str | None, b: str | None) -> str | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if parse_ts(a) >= parse_ts(b) else b


def run_incremental(
    client: ApiClient,
    sink: DuckDBSink,
    store: StateStore,
    *,
    path: str = "/orders",
    page_size: int = 200,
    lookback: timedelta = timedelta(minutes=15),
    on_page_committed: Callable[[int], None] | None = None,
) -> RunResult:
    """Fetch everything changed since the last watermark and upsert it into ``sink``.

    Guarantees:

    * **Resumable** – after each page the cursor is checkpointed; a crashed run continues
      from the last committed page instead of starting over.
    * **At-least-once + idempotent** – a page may be re-fetched after a crash, but the
      upsert only applies strictly newer versions, so replays don't change the table.
    * **Late data tolerant** – the query starts at ``watermark - lookback`` so rows whose
      ``updated_at`` lands slightly behind the watermark are still picked up.
    * The watermark only advances to the **max ``updated_at`` actually seen** (never to the
      client's wall clock) and only once the run completes.
    """
    started = time.perf_counter()
    retries_before = client.stats["retries"]
    state = store.load()

    if state.in_progress is not None:
        ckpt = state.in_progress
        mode = "resumed"
        log.info("resuming run %s after page %d", ckpt.run_id, ckpt.pages_done)
    else:
        since = (
            format_ts(parse_ts(state.watermark) - lookback) if state.watermark else None
        )
        ckpt = Checkpoint(
            run_id=uuid.uuid4().hex[:12], since=since, cursor=None, max_seen=state.watermark
        )
        mode = "incremental" if since else "full"
        state.in_progress = ckpt
        store.save(state)

    params: dict[str, object] = {"limit": page_size}
    if ckpt.since:
        params["updated_since"] = ckpt.since

    counts = UpsertCounts()
    pages = fetched = 0
    for page in iter_pages(client, path, params=params, start_cursor=ckpt.cursor):
        counts += sink.upsert(page.records, ckpt.run_id)
        pages += 1
        fetched += len(page.records)
        for rec in page.records:
            ckpt.max_seen = _max_ts(ckpt.max_seen, rec["updated_at"])
        # Commit to the sink first, then checkpoint: a crash in between only causes a replay.
        ckpt.cursor = page.next_cursor
        ckpt.pages_done += 1
        store.save(state)
        if on_page_committed is not None:
            on_page_committed(ckpt.pages_done)

    result = RunResult(
        run_id=ckpt.run_id,
        mode=mode,
        since=ckpt.since,
        new_watermark=ckpt.max_seen,
        pages=pages,
        fetched=fetched,
        inserted=counts.inserted,
        updated=counts.updated,
        unchanged=counts.unchanged,
        retries=client.stats["retries"] - retries_before,
        duration_s=round(time.perf_counter() - started, 3),
    )
    state.watermark = ckpt.max_seen
    state.in_progress = None
    state.last_run = asdict(result)
    store.save(state)
    sink.log_run({k: v for k, v in asdict(result).items() if k != "duration_s"})
    log.info("run %s (%s) done: %s", result.run_id, mode, result)
    return result
