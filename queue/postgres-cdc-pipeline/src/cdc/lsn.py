"""Helpers for PostgreSQL log sequence numbers (LSNs).

PostgreSQL prints an LSN as two hex numbers ``"16/B374D848"`` (high and low 32 bits).
Internally we keep LSNs as plain ints so they can be compared and stored as BIGINT.
"""

from __future__ import annotations


def lsn_to_int(lsn: str) -> int:
    """Convert ``'X/Y'`` text form to an integer."""
    try:
        high, low = lsn.strip().split("/")
        value = (int(high, 16) << 32) | int(low, 16)
    except ValueError as exc:
        raise ValueError(f"invalid LSN: {lsn!r}") from exc
    if int(low, 16) > 0xFFFFFFFF:
        raise ValueError(f"invalid LSN: {lsn!r}")
    return value


def int_to_lsn(value: int) -> str:
    """Convert an integer LSN back to PostgreSQL's ``'X/Y'`` text form."""
    if value < 0 or value > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"LSN out of range: {value}")
    return f"{value >> 32:X}/{value & 0xFFFFFFFF:X}"
