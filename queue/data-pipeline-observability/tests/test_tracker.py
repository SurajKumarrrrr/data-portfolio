from datetime import timedelta

import pytest

from conftest import T0
from pipeobs.models import RunStatus
from pipeobs.tracker import track_run


def fake_clock(times):
    it = iter(times)
    return lambda: next(it)


def test_success_records_rows_and_duration(store):
    clock = fake_clock([T0, T0 + timedelta(seconds=90)])
    with track_run(store, "etl", clock=clock) as run:
        run.rows_written = 42
    [r] = store.runs("etl", T0 + timedelta(hours=1))
    assert r.status is RunStatus.SUCCESS
    assert r.rows_written == 42
    assert r.duration_s == 90


def test_exception_is_recorded_and_reraised(store):
    clock = fake_clock([T0, T0 + timedelta(seconds=5)])
    with pytest.raises(ValueError), track_run(store, "etl", clock=clock):
        int("not a number")
    [r] = store.runs("etl", T0 + timedelta(hours=1))
    assert r.status is RunStatus.FAILED
    assert r.error.startswith("ValueError")


def test_real_clock_works(store):
    with track_run(store, "etl") as run:
        run.rows_written = 1
    assert store.pipelines() == ["etl"]
