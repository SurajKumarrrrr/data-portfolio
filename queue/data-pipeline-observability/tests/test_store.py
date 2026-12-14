from datetime import timedelta

import pytest

from conftest import T0
from pipeobs.models import RunStatus, Severity
from pipeobs.store import MetadataStore


def test_record_and_read_back(store):
    rid = store.record_run("p", T0, T0 + timedelta(minutes=5), RunStatus.SUCCESS, rows_written=10)
    [run] = store.runs("p", T0 + timedelta(hours=1))
    assert run.run_id == rid
    assert run.duration_s == 300
    assert run.rows_written == 10
    assert store.pipelines() == ["p"]


def test_as_of_hides_future_starts_and_masks_future_finishes(store):
    store.record_run("p", T0, T0 + timedelta(hours=2), RunStatus.SUCCESS, rows_written=10)
    assert store.runs("p", T0 - timedelta(minutes=1)) == []
    [mid] = store.runs("p", T0 + timedelta(hours=1))
    assert mid.status is RunStatus.RUNNING
    assert mid.finished_at is None and mid.rows_written is None
    assert store.last_success("p", T0 + timedelta(hours=1)) is None
    assert store.last_success("p", T0 + timedelta(hours=3)) is not None


def test_runs_newest_first_and_status_filter(store):
    for d in range(3):
        status = RunStatus.FAILED if d == 2 else RunStatus.SUCCESS
        store.record_run("p", T0 + timedelta(days=d), T0 + timedelta(days=d, minutes=1), status)
    as_of = T0 + timedelta(days=5)
    runs = store.runs("p", as_of)
    assert [r.started_at for r in runs] == sorted((r.started_at for r in runs), reverse=True)
    assert store.last_success("p", as_of).started_at == T0 + timedelta(days=1)


def test_naive_timestamps_rejected(store):
    with pytest.raises(ValueError):
        store.start_run("p", T0.replace(tzinfo=None))


def test_finish_unknown_run_and_running_status(store):
    with pytest.raises(KeyError):
        store.finish_run("nope", T0, RunStatus.SUCCESS)
    rid = store.start_run("p", T0)
    with pytest.raises(ValueError):
        store.finish_run(rid, T0, RunStatus.RUNNING)


def test_alert_state_upsert(store):
    assert store.get_alert_state("k") is None
    store.set_alert_state("k", Severity.FAIL, T0)
    store.set_alert_state("k", Severity.OK, None)
    state = store.get_alert_state("k")
    assert state.status is Severity.OK and state.last_sent_at is None


def test_file_backed_store_persists(tmp_path):
    path = tmp_path / "sub" / "obs.db"
    s = MetadataStore(path)
    s.record_run("p", T0, T0 + timedelta(minutes=1), RunStatus.SUCCESS)
    s.close()
    assert len(MetadataStore(path).runs("p", T0 + timedelta(days=1))) == 1
