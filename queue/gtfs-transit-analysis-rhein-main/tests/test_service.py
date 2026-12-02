import datetime as dt

from gtfs_transit.service import active_services, active_trips


def test_weekday_and_sunday(mini_feed):
    assert active_services(mini_feed, dt.date(2026, 12, 9)) == {"WD"}
    assert active_services(mini_feed, dt.date(2026, 12, 13)) == {"SU"}
    assert active_services(mini_feed, dt.date(2026, 12, 12)) == set()


def test_holiday_exception_swaps_service(mini_feed):
    # 25 Dec 2026 is a Friday but runs Sunday service
    assert active_services(mini_feed, dt.date(2026, 12, 25)) == {"SU"}


def test_outside_feed_window(mini_feed):
    assert active_services(mini_feed, dt.date(2027, 7, 1)) == set()


def test_active_trips(mini_feed):
    trips = active_trips(mini_feed, dt.date(2026, 12, 13))
    assert trips["trip_id"].tolist() == ["R1_SU"]
