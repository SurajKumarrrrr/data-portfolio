import datetime as dt

import numpy as np
import pytest

from gtfs_transit.routing import build_timetable, earliest_arrival, nearest_stop
from gtfs_transit.service import active_trips


@pytest.fixture
def timetable(mini_feed):
    trips = active_trips(mini_feed, dt.date(2026, 12, 9))
    return build_timetable(mini_feed.stops, mini_feed.stop_times, trips["trip_id"])


def test_transfer_with_two_minute_change(timetable):
    tt = earliest_arrival(timetable, "A", 7 * 3600 + 59 * 60)
    assert tt["B"] == 6  # bus 08:00 -> 08:05
    assert tt["C"] == 11
    assert tt["D"] == 21  # bus arrives 08:10, rail leaves 08:12, arrives 08:20


def test_longer_change_misses_connection(timetable):
    tt = earliest_arrival(timetable, "A", 7 * 3600 + 59 * 60, min_change_s=180)
    assert tt["D"] == 34  # must wait for the 08:25 rail, arrives 08:33


def test_footpath_to_nearby_stop(timetable):
    tt = earliest_arrival(timetable, "A", 7 * 3600 + 59 * 60)
    # C2 is ~111 m from C: 111 * 1.3 / 1.2 s ~= 2 min walk after 08:10
    assert tt["C2"] == pytest.approx(13, abs=0.1)
    assert np.isinf(tt["E"])


def test_horizon_and_no_backwards_travel(timetable):
    tt = earliest_arrival(timetable, "D", 8 * 3600)
    assert np.isinf(tt["A"])  # no trips leave D
    late = earliest_arrival(timetable, "A", 8 * 3600 + 21 * 60)
    assert np.isinf(late["B"])  # last bus left 08:20


def test_nearest_stop(mini_feed):
    assert nearest_stop(mini_feed.stops, 50.1002, 8.6135) == "B"
