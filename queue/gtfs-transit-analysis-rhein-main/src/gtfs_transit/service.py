"""Service-calendar logic: which service_ids run on a given date."""

from __future__ import annotations

import datetime as dt

from gtfs_transit.feed import Feed

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def active_services(feed: Feed, date: dt.date) -> set[str]:
    """Return service_ids active on `date`.

    calendar.txt defines the regular weekly pattern within a date range;
    calendar_dates.txt adds (exception_type=1) or removes (=2) single days,
    e.g. public holidays running Sunday service.
    """
    ymd = date.strftime("%Y%m%d")
    day_col = WEEKDAYS[date.weekday()]
    cal = feed.calendar
    active: set[str] = set()
    if not cal.empty:
        in_range = (cal["start_date"] <= ymd) & (cal["end_date"] >= ymd)
        runs = cal[day_col].astype(str) == "1"
        active = set(cal.loc[in_range & runs, "service_id"])
    cd = feed.calendar_dates
    if not cd.empty:
        today = cd[cd["date"] == ymd]
        active |= set(today.loc[today["exception_type"] == 1, "service_id"])
        active -= set(today.loc[today["exception_type"] == 2, "service_id"])
    return active


def active_trips(feed: Feed, date: dt.date):
    """Trips table restricted to services running on `date`."""
    services = active_services(feed, date)
    return feed.trips[feed.trips["service_id"].isin(services)]
