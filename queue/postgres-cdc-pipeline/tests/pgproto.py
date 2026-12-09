"""A tiny pgoutput *encoder* so the decoder and sink can be tested without a server."""

from __future__ import annotations

import struct
from datetime import UTC, datetime

PG_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
TS = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


def _ts(dt: datetime) -> bytes:
    delta = dt - PG_EPOCH
    micros = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    return struct.pack("!q", micros)


def _s(text: str) -> bytes:
    return text.encode() + b"\x00"


def begin(final_lsn: int, xid: int, ts: datetime = TS) -> bytes:
    return b"B" + struct.pack("!Q", final_lsn) + _ts(ts) + struct.pack("!I", xid)


def commit(commit_lsn: int, end_lsn: int, ts: datetime = TS) -> bytes:
    return b"C" + b"\x00" + struct.pack("!QQ", commit_lsn, end_lsn) + _ts(ts)


def relation(
    rel_id: int,
    name: str,
    columns: list[tuple[str, int, int, bool]],
    namespace: str = "shop",
    identity: str = "d",
) -> bytes:
    """columns: (name, type_oid, typmod, is_key)."""
    out = b"R" + struct.pack("!I", rel_id) + _s(namespace) + _s(name)
    out += identity.encode() + struct.pack("!h", len(columns))
    for col, oid, typmod, is_key in columns:
        out += struct.pack("!b", 1 if is_key else 0) + _s(col) + struct.pack("!Ii", oid, typmod)
    return out


def tuple_data(values: list[str | None | object]) -> bytes:
    """``None`` -> null, ``...`` (Ellipsis) -> unchanged TOAST, str -> text."""
    out = struct.pack("!h", len(values))
    for v in values:
        if v is None:
            out += b"n"
        elif v is Ellipsis:
            out += b"u"
        else:
            raw = str(v).encode()
            out += b"t" + struct.pack("!i", len(raw)) + raw
    return out


def insert(rel_id: int, values: list) -> bytes:
    return b"I" + struct.pack("!I", rel_id) + b"N" + tuple_data(values)


def update(rel_id: int, new: list, old: list | None = None, old_kind: str = "K") -> bytes:
    out = b"U" + struct.pack("!I", rel_id)
    if old is not None:
        out += old_kind.encode() + tuple_data(old)
    return out + b"N" + tuple_data(new)


def delete(rel_id: int, old: list, old_kind: str = "K") -> bytes:
    return b"D" + struct.pack("!I", rel_id) + old_kind.encode() + tuple_data(old)


def truncate(rel_ids: list[int], options: int = 0) -> bytes:
    return b"T" + struct.pack("!ib", len(rel_ids), options) + b"".join(
        struct.pack("!I", r) for r in rel_ids
    )


# numeric(10,2) typmod = ((10 << 16) | 2) + 4
NUMERIC_10_2 = ((10 << 16) | 2) + 4
ORDERS_COLUMNS = [
    ("order_id", 20, -1, True),
    ("status", 25, -1, False),
    ("amount_eur", 1700, NUMERIC_10_2, False),
    ("notes", 25, -1, False),
    ("updated_at", 1184, -1, False),
]
