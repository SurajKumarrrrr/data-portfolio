from __future__ import annotations

from datetime import timedelta

import pytest

from ingest.pipeline import run_incremental
from ingest.reconcile import reconcile
from ingest.source_api import FakeOrdersAPI
from tests.conftest import make_client


class Crash(RuntimeError):
    pass


def test_full_then_incremental(api, client, sink, store):
    first = run_incremental(client, sink, store, page_size=50)
    assert first.mode == "full" and first.inserted == 300 and first.pages == 6
    state = store.load()
    assert state.in_progress is None and state.watermark == first.new_watermark

    api.advance(minutes=60, n_new=10, n_updates=20)
    second = run_incremental(client, sink, store, page_size=50, lookback=timedelta(0))
    assert second.mode == "incremental"
    assert (second.inserted, second.updated) == (10, 20)
    assert reconcile(api.snapshot(), sink.snapshot()).ok


def test_no_changes_means_no_new_rows(api, client, sink, store):
    run_incremental(client, sink, store, page_size=50)
    again = run_incremental(client, sink, store, page_size=50)
    assert again.inserted == again.updated == 0
    assert store.load().watermark == again.new_watermark


def test_crash_and_resume_from_checkpoint(api, client, sink, store):
    def crash_after_two(page_no: int) -> None:
        if page_no == 2:
            raise Crash

    with pytest.raises(Crash):
        run_incremental(client, sink, store, page_size=50, on_page_committed=crash_after_two)
    ckpt = store.load().in_progress
    assert ckpt is not None and ckpt.pages_done == 2 and ckpt.cursor
    assert sink.row_count() == 100

    resumed = run_incremental(client, sink, store, page_size=50)
    assert resumed.mode == "resumed" and resumed.run_id == ckpt.run_id
    assert resumed.pages == 4 and resumed.inserted == 200
    assert reconcile(api.snapshot(), sink.snapshot()).ok


def test_survives_flaky_api(sink, store):
    api = FakeOrdersAPI(seed=3, n_initial=400, max_page_size=50, failure_rate=0.2,
                        rate_limit_rate=0.1)
    client = make_client(api, max_attempts=10)
    result = run_incremental(client, sink, store, page_size=50)
    assert result.retries > 0 and api.error_count == result.retries
    assert reconcile(api.snapshot(), sink.snapshot()).ok


def test_lookback_catches_late_arrivals(sink, store, tmp_path):
    from ingest.sink import DuckDBSink
    from ingest.state import StateStore

    def scenario(lookback: timedelta, s, st):
        api = FakeOrdersAPI(seed=11, n_initial=200, max_page_size=50,
                            late_arrival_rate=0.3, max_lateness=timedelta(minutes=10))
        client = make_client(api)
        run_incremental(client, s, st, page_size=50, lookback=lookback)
        for _ in range(5):
            api.advance(minutes=30, n_new=40, n_updates=40)
            run_incremental(client, s, st, page_size=50, lookback=lookback)
        return reconcile(api.snapshot(), s.snapshot())

    assert scenario(timedelta(minutes=15), sink, store).ok
    other_sink = DuckDBSink(":memory:")
    no_lookback = scenario(timedelta(0), other_sink, StateStore(tmp_path / "s0.json"))
    other_sink.close()
    assert not no_lookback.ok and no_lookback.missing + no_lookback.stale > 0


def test_reconcile_counts():
    rep = reconcile({1: ("a",), 2: ("b",), 3: ("c",)}, {1: ("a",), 2: ("old",), 4: ("x",)})
    assert (rep.missing, rep.stale, rep.extra, rep.ok) == (1, 1, 1, False)
