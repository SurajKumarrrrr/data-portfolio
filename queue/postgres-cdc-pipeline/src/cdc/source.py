"""PostgreSQL side: publication, logical replication slot, reading and acknowledging changes.

We use the SQL interface (``pg_logical_slot_peek_binary_changes`` + ``pg_replication_slot_advance``)
rather than the streaming replication protocol. Peek does not consume anything, so the slot is
only moved forward *after* the sink has durably committed — this gives at-least-once delivery,
and the sink's LSN checkpoint turns that into effectively-once.
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg
from psycopg import sql

from cdc.lsn import int_to_lsn, lsn_to_int


@dataclass(frozen=True)
class SlotInfo:
    name: str
    plugin: str
    confirmed_flush_lsn: int
    active: bool


class ReplicationSource:
    def __init__(self, conn: psycopg.Connection, slot: str, publication: str) -> None:
        if not conn.autocommit:
            raise ValueError("ReplicationSource needs an autocommit connection")
        self.conn = conn
        self.slot = slot
        self.publication = publication

    # --- setup -------------------------------------------------------------------------
    def ensure_publication(self, tables: list[str]) -> None:
        """Create the publication for ``tables`` if it does not exist yet."""
        exists = self.conn.execute(
            "SELECT 1 FROM pg_publication WHERE pubname = %s", (self.publication,)
        ).fetchone()
        if exists:
            return
        idents = sql.SQL(", ").join(sql.Identifier(*t.split(".")) for t in tables)
        self.conn.execute(
            sql.SQL("CREATE PUBLICATION {} FOR TABLE {}").format(
                sql.Identifier(self.publication), idents
            )
        )

    def ensure_slot(self) -> SlotInfo:
        info = self.slot_info()
        if info is None:
            self.conn.execute(
                "SELECT pg_create_logical_replication_slot(%s, 'pgoutput')", (self.slot,)
            )
            info = self.slot_info()
            assert info is not None
        if info.plugin != "pgoutput":
            raise RuntimeError(f"slot {self.slot!r} uses plugin {info.plugin!r}, need pgoutput")
        return info

    def drop_slot(self) -> None:
        if self.slot_info() is not None:
            self.conn.execute("SELECT pg_drop_replication_slot(%s)", (self.slot,))

    # --- reading -----------------------------------------------------------------------
    def slot_info(self) -> SlotInfo | None:
        row = self.conn.execute(
            "SELECT slot_name, plugin, confirmed_flush_lsn::text, active "
            "FROM pg_replication_slots WHERE slot_name = %s",
            (self.slot,),
        ).fetchone()
        if row is None:
            return None
        return SlotInfo(row[0], row[1], lsn_to_int(row[2]), row[3])

    def peek(self, max_changes: int) -> list[tuple[int, bytes]]:
        """Return up to ~``max_changes`` raw pgoutput messages without consuming them.

        PostgreSQL only stops at a transaction boundary, so a batch never splits a transaction
        (it may slightly exceed ``max_changes``).
        """
        rows = self.conn.execute(
            "SELECT lsn::text, data FROM pg_logical_slot_peek_binary_changes("
            "%s, NULL, %s, 'proto_version', '1', 'publication_names', %s)",
            (self.slot, max_changes, self.publication),
        ).fetchall()
        return [(lsn_to_int(lsn), bytes(data)) for lsn, data in rows]

    def advance(self, lsn: int) -> None:
        """Acknowledge everything up to ``lsn`` so PostgreSQL can recycle WAL."""
        self.conn.execute(
            "SELECT pg_replication_slot_advance(%s, %s::pg_lsn)", (self.slot, int_to_lsn(lsn))
        )

    def lag_bytes(self) -> int:
        """WAL bytes written by the server that the slot has not confirmed yet."""
        row = self.conn.execute(
            "SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), confirmed_flush_lsn)::bigint "
            "FROM pg_replication_slots WHERE slot_name = %s",
            (self.slot,),
        ).fetchone()
        return int(row[0]) if row else 0
