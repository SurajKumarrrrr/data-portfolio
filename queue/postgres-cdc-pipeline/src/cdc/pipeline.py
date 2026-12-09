"""The sync loop: peek -> decode -> apply to sink (atomic with checkpoint) -> advance slot."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from cdc.pgoutput import PgOutputDecoder, group_transactions
from cdc.sink import DuckDBSink
from cdc.source import ReplicationSource

log = logging.getLogger(__name__)


@dataclass
class SyncStats:
    batches: int = 0
    transactions: int = 0
    skipped_transactions: int = 0
    changes: int = 0
    seconds: float = 0.0
    last_lsn: int = 0

    @property
    def changes_per_second(self) -> float:
        return self.changes / self.seconds if self.seconds else 0.0


def sync_once(
    source: ReplicationSource,
    sink: DuckDBSink,
    batch_size: int,
    *,
    acknowledge: bool = True,
) -> SyncStats:
    """Process one batch. ``acknowledge=False`` simulates a crash before advancing the slot."""
    stats = SyncStats()
    raw = source.peek(batch_size)
    if not raw:
        return stats
    decoder = PgOutputDecoder()  # each peek is a new decoding session: relations are re-sent
    txns = group_transactions([(lsn, decoder.decode(data)) for lsn, data in raw])
    if not txns:
        return stats
    result = sink.apply(txns)
    if acknowledge:
        source.advance(txns[-1].end_lsn)
    stats.batches = 1
    stats.transactions = result.transactions
    stats.skipped_transactions = result.skipped_transactions
    stats.changes = result.changes
    stats.last_lsn = txns[-1].end_lsn
    return stats


def run_sync(
    source: ReplicationSource,
    sink: DuckDBSink,
    batch_size: int = 1000,
    max_batches: int | None = None,
) -> SyncStats:
    """Drain the slot until no changes are left (or ``max_batches`` is reached)."""
    total = SyncStats()
    # If the sink is ahead of the slot (crash after sink commit), fast-forward the slot.
    info = source.ensure_slot()
    checkpoint = sink.checkpoint()
    if checkpoint > info.confirmed_flush_lsn:
        log.info("sink checkpoint ahead of slot; advancing slot")
        source.advance(checkpoint)
    start = time.perf_counter()
    while max_batches is None or total.batches < max_batches:
        stats = sync_once(source, sink, batch_size)
        if stats.batches == 0:
            break
        total.batches += 1
        total.transactions += stats.transactions
        total.skipped_transactions += stats.skipped_transactions
        total.changes += stats.changes
        total.last_lsn = stats.last_lsn
        log.info(
            "batch %d: %d txns, %d changes", total.batches, stats.transactions, stats.changes
        )
    total.seconds = time.perf_counter() - start
    return total
