import shutil
import zipfile

import pandas as pd
import pytest

from gtfs_transit.feed import FeedError, clip_to_bbox, load_feed, mode_of, parse_gtfs_time


def test_parse_gtfs_time_handles_after_midnight_and_blanks():
    s = pd.Series(["08:00:00", "25:10:30", "7:05:00", None, ""])
    out = parse_gtfs_time(s)
    assert out.iloc[:3].tolist() == [28800, 90630, 25500]
    assert out.iloc[3:].isna().all()


def test_parse_gtfs_time_rejects_garbage():
    with pytest.raises(FeedError):
        parse_gtfs_time(pd.Series(["8 o'clock"]))


def test_load_directory_types_columns(mini_feed):
    assert len(mini_feed.stops) == 6
    assert mini_feed.stop_times["departure_s"].dtype == "Int64"
    assert mini_feed.routes["route_type"].tolist() == [3, 2]
    assert mini_feed.trips["direction_id"].dtype == int


def test_load_zip_matches_directory(mini_dir, tmp_path, mini_feed):
    zpath = tmp_path / "feed.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in mini_dir.glob("*.txt"):
            zf.write(f, f.name)
    zfeed = load_feed(zpath)
    pd.testing.assert_frame_equal(zfeed.stop_times, mini_feed.stop_times)


def test_missing_required_file_raises(mini_dir, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(mini_dir, broken)
    (broken / "stop_times.txt").unlink()
    with pytest.raises(FeedError, match="stop_times"):
        load_feed(broken)


def test_clip_to_bbox_drops_trips_with_one_stop(mini_feed):
    # keep only A, B, C (and C2): R2 trips keep just C and must vanish
    clipped = clip_to_bbox(mini_feed, (50.09, 8.59, 50.11, 8.63))
    assert set(clipped.stops["stop_id"]) == {"A", "B", "C", "C2"}
    assert not clipped.trips["trip_id"].str.startswith("R2").any()
    assert set(clipped.routes["route_id"]) == {"R1"}


def test_mode_of_basic_and_extended():
    rt = pd.Series([0, 1, 2, 3, 109, 700, 900, 1700])
    assert mode_of(rt).tolist() == ["tram", "subway", "rail", "bus", "rail", "bus",
                                    "tram", "other"]
