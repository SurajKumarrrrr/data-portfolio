"""Decoder for PostgreSQL's built-in ``pgoutput`` logical replication protocol (version 1).

``pgoutput`` is the plugin used by native logical replication, so it ships with every
PostgreSQL >= 10 (including managed services such as RDS / Cloud SQL / Azure) and needs no
extension like wal2json. The trade-off is a binary message format, decoded here.

Message reference: https://www.postgresql.org/docs/current/protocol-logicalrep-message-formats.html
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Final

PG_EPOCH: Final = datetime(2000, 1, 1, tzinfo=UTC)


class _Unchanged:
    """Sentinel for an unchanged TOASTed value: the server did not send it."""

    _instance: _Unchanged | None = None

    def __new__(cls) -> _Unchanged:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNCHANGED_TOAST"


UNCHANGED_TOAST: Final = _Unchanged()

Value = str | None | _Unchanged


@dataclass(frozen=True)
class Column:
    name: str
    type_oid: int
    type_modifier: int
    is_key: bool


@dataclass(frozen=True)
class Relation:
    relation_id: int
    namespace: str
    name: str
    replica_identity: str  # d=default, n=nothing, f=full, i=index
    columns: tuple[Column, ...]

    @property
    def qualified_name(self) -> str:
        return f"{self.namespace}.{self.name}"

    @property
    def key_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.is_key)


@dataclass(frozen=True)
class Begin:
    final_lsn: int
    commit_ts: datetime
    xid: int


@dataclass(frozen=True)
class Commit:
    commit_lsn: int
    end_lsn: int
    commit_ts: datetime


@dataclass(frozen=True)
class RowChange:
    """An INSERT / UPDATE / DELETE resolved against its relation."""

    op: str  # "insert" | "update" | "delete"
    relation: Relation
    new: dict[str, Value] | None
    old: dict[str, Value] | None  # key columns (or full row with REPLICA IDENTITY FULL)


@dataclass(frozen=True)
class Truncate:
    relations: tuple[Relation, ...]
    cascade: bool
    restart_identity: bool


@dataclass(frozen=True)
class Ignored:
    """Messages we parse past but do not act on (Origin, Type, logical Message)."""

    tag: str


Message = Begin | Commit | Relation | RowChange | Truncate | Ignored


class DecodeError(ValueError):
    pass


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def _take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise DecodeError(f"truncated message at byte {self.pos} (need {n})")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def byte(self) -> str:
        return self._take(1).decode("ascii")

    def int8(self) -> int:
        return struct.unpack("!b", self._take(1))[0]

    def int16(self) -> int:
        return struct.unpack("!h", self._take(2))[0]

    def int32(self) -> int:
        return struct.unpack("!i", self._take(4))[0]

    def uint32(self) -> int:
        return struct.unpack("!I", self._take(4))[0]

    def int64(self) -> int:
        return struct.unpack("!q", self._take(8))[0]

    def uint64(self) -> int:
        return struct.unpack("!Q", self._take(8))[0]

    def string(self) -> str:
        end = self.data.find(b"\x00", self.pos)
        if end == -1:
            raise DecodeError("unterminated string")
        value = self.data[self.pos : end].decode("utf-8")
        self.pos = end + 1
        return value

    def timestamp(self) -> datetime:
        return PG_EPOCH + timedelta(microseconds=self.int64())


class PgOutputDecoder:
    """Stateful decoder: keeps the relation cache that row messages refer to."""

    def __init__(self) -> None:
        self.relations: dict[int, Relation] = {}

    def decode(self, data: bytes) -> Message:
        if not data:
            raise DecodeError("empty message")
        r = _Reader(data)
        tag = r.byte()
        if tag == "B":
            return Begin(final_lsn=r.uint64(), commit_ts=r.timestamp(), xid=r.uint32())
        if tag == "C":
            r.int8()  # flags, currently unused
            return Commit(commit_lsn=r.uint64(), end_lsn=r.uint64(), commit_ts=r.timestamp())
        if tag == "R":
            return self._relation(r)
        if tag == "I":
            rel = self._lookup(r.uint32())
            if r.byte() != "N":
                raise DecodeError("INSERT without new tuple")
            return RowChange("insert", rel, new=self._tuple(r, rel), old=None)
        if tag == "U":
            rel = self._lookup(r.uint32())
            kind = r.byte()
            old = None
            if kind in ("K", "O"):
                old = self._tuple(r, rel)
                kind = r.byte()
            if kind != "N":
                raise DecodeError(f"UPDATE: expected new tuple, got {kind!r}")
            return RowChange("update", rel, new=self._tuple(r, rel), old=old)
        if tag == "D":
            rel = self._lookup(r.uint32())
            kind = r.byte()
            if kind not in ("K", "O"):
                raise DecodeError(f"DELETE: expected old tuple, got {kind!r}")
            return RowChange("delete", rel, new=None, old=self._tuple(r, rel))
        if tag == "T":
            n = r.int32()
            options = r.int8()
            rels = tuple(self._lookup(r.uint32()) for _ in range(n))
            return Truncate(rels, cascade=bool(options & 1), restart_identity=bool(options & 2))
        if tag in ("O", "Y", "M"):
            return Ignored(tag)
        raise DecodeError(f"unknown message tag {tag!r}")

    def _relation(self, r: _Reader) -> Relation:
        rel_id = r.uint32()
        namespace = r.string()
        name = r.string()
        replica_identity = chr(r.int8())
        cols = []
        for _ in range(r.int16()):
            flags = r.int8()
            cols.append(
                Column(
                    name=r.string(),
                    type_oid=r.uint32(),
                    type_modifier=r.int32(),
                    is_key=bool(flags & 1),
                )
            )
        rel = Relation(rel_id, namespace, name, replica_identity, tuple(cols))
        self.relations[rel_id] = rel
        return rel

    def _lookup(self, rel_id: int) -> Relation:
        try:
            return self.relations[rel_id]
        except KeyError:
            raise DecodeError(f"row for unknown relation id {rel_id}") from None

    @staticmethod
    def _tuple(r: _Reader, rel: Relation) -> dict[str, Value]:
        n = r.int16()
        if n != len(rel.columns):
            raise DecodeError(
                f"{rel.qualified_name}: tuple has {n} columns, relation has {len(rel.columns)}"
            )
        values: dict[str, Value] = {}
        for col in rel.columns:
            kind = r.byte()
            if kind == "n":
                values[col.name] = None
            elif kind == "u":
                values[col.name] = UNCHANGED_TOAST
            elif kind == "t":
                values[col.name] = r._take(r.int32()).decode("utf-8")
            else:
                raise DecodeError(f"unsupported tuple value kind {kind!r}")
        return values


@dataclass
class Transaction:
    xid: int
    commit_lsn: int
    end_lsn: int
    commit_ts: datetime
    changes: list[RowChange | Truncate] = field(default_factory=list)


def group_transactions(
    messages: list[tuple[int, Message]],
) -> list[Transaction]:
    """Group decoded ``(lsn, message)`` pairs into committed transactions.

    A trailing transaction without its COMMIT is dropped: it will be re-read next time
    because the slot is only advanced to the last *complete* commit.
    """
    txns: list[Transaction] = []
    current: Transaction | None = None
    for _lsn, msg in messages:
        if isinstance(msg, Begin):
            current = Transaction(msg.xid, msg.final_lsn, 0, msg.commit_ts)
        elif isinstance(msg, Commit):
            if current is None:
                raise DecodeError("COMMIT without BEGIN")
            current.end_lsn = msg.end_lsn
            current.commit_lsn = msg.commit_lsn
            txns.append(current)
            current = None
        elif isinstance(msg, RowChange | Truncate):
            if current is None:
                raise DecodeError("row change outside a transaction")
            current.changes.append(msg)
    return txns
