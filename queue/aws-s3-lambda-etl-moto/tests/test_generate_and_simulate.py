from s3etl.generate import STORES, generate_files
from s3etl.simulate import run


def test_generator_is_deterministic():
    a = generate_files(n_days=2, seed=7)
    b = generate_files(n_days=2, seed=7)
    assert [(f.key, f.body) for f in a] == [(f.key, f.body) for f in b]
    assert len(a) == 2 * len(STORES) + 2
    assert any(" " in f.key for f in a)


def test_simulation_invariants():
    s = run(seed=1, n_days=2)
    assert s["files_quarantined"] == 1
    assert s["rows_in"] == s["rows_valid_first_pass"] + s["rows_rejected"]
    assert s["replays_skipped_as_duplicate"] == s["replayed_events"]
    assert s["curated_duplicate_order_lines"] == 0
    assert s["corrected_reupload"]["stale_outputs_deleted"] >= 1
    assert s["curated_rows"] <= s["rows_valid_first_pass"]
