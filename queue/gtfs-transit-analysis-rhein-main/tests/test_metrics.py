import datetime as dt

import numpy as np
import pytest

from gtfs_transit import metrics

WED = dt.date(2026, 12, 9)


@pytest.fixture
def con(mini_feed):
    return metrics.connect(mini_feed, WED)


def test_departures_exclude_last_stop(con):
    deps = metrics.departures_by_hour(con)
    per_stop = deps.groupby("stop_id")["departures"].sum().to_dict()
    # A and B: 3 bus trips each; C: only the 2 rail departures (bus terminates); D: none
    assert per_stop == {"A": 3, "B": 3, "C": 2}


def test_headways(con):
    hw = metrics.route_headways(con, 7, 19).set_index(["stop_id", "route_id"])
    assert hw.loc[("A", "R1"), "median_headway_min"] == 10
    assert hw.loc[("C", "R2"), "median_headway_min"] == 13


def test_route_stats_speed(con):
    stats = metrics.route_stats(con).set_index("route_id")
    # R2: C->D is ~1.0 km in 8 minutes on both trips -> ~7.5 km/h
    km = stats.loc["R2", "avg_trip_km"]
    assert km == pytest.approx(1.0, abs=0.01)
    assert stats.loc["R2", "speed_kmh"] == pytest.approx(km / (8 / 60), abs=0.1)
    assert stats.loc["R1", "trips"] == 3
    assert stats.loc["R1", "first_departure_s"] == 8 * 3600


def test_stop_service_levels(mini_feed, con):
    deps = metrics.departures_by_hour(con)
    hw = metrics.route_headways(con)
    levels = metrics.stop_service_levels(mini_feed, deps, hw).set_index("stop_id")
    assert levels.loc["C", "modes"] == "rail"
    assert bool(levels.loc["C", "has_rail"])
    assert levels.loc["A", "headway_band"] == "<=10 min"
    assert levels.loc["E", "daily_departures"] == 0
    assert levels.loc["E", "headway_band"] == "no daytime service"


@pytest.mark.parametrize("minutes,band", [(4, "<=5 min"), (10, "<=10 min"),
                                          (12, "<=15 min"), (60, ">30 min"),
                                          (np.nan, "no daytime service")])
def test_headway_band(minutes, band):
    assert metrics.headway_band(minutes) == band
