import datetime as dt

import pandas as pd

from gtfs_transit.feed import load_feed
from gtfs_transit.service import active_services
from gtfs_transit.synthetic import build_feed, build_population, fmt_time, write_feed
from gtfs_transit.validate import has_errors, validate_feed


def test_feed_is_deterministic():
    a, b = build_feed(), build_feed()
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_population_is_deterministic():
    pd.testing.assert_frame_equal(build_population(), build_population())


def test_written_feed_is_valid(tmp_path):
    feed = load_feed(write_feed(tmp_path / "feed"))
    assert not has_errors(validate_feed(feed))
    assert active_services(feed, dt.date(2026, 12, 25)) == {"SU"}
    assert active_services(feed, dt.date(2026, 12, 26)) == {"SU"}
    # stops shared between lines are not duplicated
    assert feed.stops["stop_name"].is_unique


def test_fmt_time_past_midnight():
    assert fmt_time(25 * 3600 + 61) == "25:01:01"
