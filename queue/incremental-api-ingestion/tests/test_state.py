from __future__ import annotations

from ingest.state import Checkpoint, PipelineState, StateStore


def test_missing_file_gives_empty_state(store):
    state = store.load()
    assert state.watermark is None and state.in_progress is None


def test_roundtrip_with_checkpoint(store):
    state = PipelineState(
        watermark="2026-01-01T00:00:00Z",
        in_progress=Checkpoint("abc", "2025-12-31T23:45:00Z", "cur", None, 3),
        last_run={"pages": 2},
    )
    store.save(state)
    assert store.load() == state


def test_atomic_save_leaves_no_temp_files(tmp_path):
    store = StateStore(tmp_path / "nested" / "state.json")
    for i in range(5):
        store.save(PipelineState(watermark=f"2026-01-0{i + 1}T00:00:00Z"))
    assert [p.name for p in (tmp_path / "nested").iterdir()] == ["state.json"]
    assert store.load().watermark == "2026-01-05T00:00:00Z"
