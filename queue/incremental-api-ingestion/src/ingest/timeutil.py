"""Small helpers for UTC timestamps serialised as ISO-8601 strings with a ``Z`` suffix."""

from __future__ import annotations

from datetime import UTC, datetime


def parse_ts(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and return an aware UTC datetime."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_ts(dt: datetime) -> str:
    """Format an aware datetime as ``YYYY-MM-DDTHH:MM:SSZ`` (second precision, UTC)."""
    if dt.tzinfo is None:
        raise ValueError("naive datetimes are not allowed; pass an aware UTC datetime")
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
