import pandas as pd

from gtfs_transit.feed import load_feed
from gtfs_transit.validate import has_errors, validate_feed


def test_clean_feed_only_warns_about_unused_stop(mini_feed):
    issues = validate_feed(mini_feed)
    assert not has_errors(issues)
    assert [i.check for i in issues] == ["unused_stops"]


def test_detects_orphans_and_time_travel(mini_dir, tmp_path):
    st = pd.read_csv(mini_dir / "stop_times.txt", dtype=str)
    st.loc[1, "stop_id"] = "NOPE"
    st.loc[2, "arrival_time"] = "07:00:00"  # earlier than previous stop
    for f in mini_dir.glob("*.txt"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    st.to_csv(tmp_path / "stop_times.txt", index=False)
    checks = {i.check for i in validate_feed(load_feed(tmp_path))}
    assert {"stop_times_stop_fk", "times_non_decreasing"} <= checks


def test_bbox_warning(mini_feed):
    issues = validate_feed(mini_feed, bbox=(50.0, 8.0, 50.2, 8.65))
    assert any(i.check == "stops_in_bbox" and i.count == 1 for i in issues)
