from datetime import UTC, datetime

import pytest

from cdc.pgoutput import (
    UNCHANGED_TOAST,
    Begin,
    Commit,
    DecodeError,
    Ignored,
    PgOutputDecoder,
    Relation,
    RowChange,
    Truncate,
    group_transactions,
)
from pgproto import (
    NUMERIC_10_2,
    ORDERS_COLUMNS,
    TS,
    begin,
    commit,
    delete,
    insert,
    relation,
    truncate,
    update,
)


@pytest.fixture
def decoder() -> PgOutputDecoder:
    d = PgOutputDecoder()
    d.decode(relation(16384, "orders", ORDERS_COLUMNS))
    return d


def test_begin_and_commit() -> None:
    d = PgOutputDecoder()
    b = d.decode(begin(final_lsn=500, xid=731))
    c = d.decode(commit(commit_lsn=500, end_lsn=548))
    assert b == Begin(final_lsn=500, commit_ts=TS, xid=731)
    assert c == Commit(commit_lsn=500, end_lsn=548, commit_ts=TS)


def test_relation_is_cached_with_keys_and_typmod(decoder: PgOutputDecoder) -> None:
    rel = decoder.relations[16384]
    assert isinstance(rel, Relation)
    assert rel.qualified_name == "shop.orders"
    assert rel.key_columns == ("order_id",)
    assert rel.columns[2].type_modifier == NUMERIC_10_2


def test_insert(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(insert(16384, ["1", "pending", "12.50", None, "2026-01-05 08:00:00+00"]))
    assert isinstance(msg, RowChange)
    assert msg.op == "insert" and msg.old is None
    assert msg.new == {
        "order_id": "1",
        "status": "pending",
        "amount_eur": "12.50",
        "notes": None,
        "updated_at": "2026-01-05 08:00:00+00",
    }


def test_update_with_unchanged_toast_and_no_old_tuple(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(update(16384, ["1", "paid", "12.50", ..., "2026-01-05 09:00:00+00"]))
    assert isinstance(msg, RowChange)
    assert msg.old is None
    assert msg.new["notes"] is UNCHANGED_TOAST
    assert msg.new["status"] == "paid"


def test_update_with_key_change_carries_old_key(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(
        update(16384, ["2", "paid", "1.00", None, "x"], old=["1", None, None, None, None])
    )
    assert msg.old == {
        "order_id": "1",
        "status": None,
        "amount_eur": None,
        "notes": None,
        "updated_at": None,
    }
    assert msg.new["order_id"] == "2"


def test_delete(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(delete(16384, ["7", None, None, None, None]))
    assert isinstance(msg, RowChange)
    assert msg.op == "delete" and msg.new is None
    assert msg.old["order_id"] == "7"


def test_truncate_flags(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(truncate([16384], options=3))
    assert isinstance(msg, Truncate)
    assert msg.cascade and msg.restart_identity
    assert msg.relations[0].name == "orders"


def test_utf8_values(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(insert(16384, ["1", "pending", "1.00", "Grüße aus Höchst", "x"]))
    assert msg.new["notes"] == "Grüße aus Höchst"


def test_ignored_messages() -> None:
    assert PgOutputDecoder().decode(b"Y" + b"\x00" * 6) == Ignored("Y")


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"", "empty"),
        (b"Z", "unknown message tag"),
        (b"B\x00\x00", "truncated"),
    ],
)
def test_malformed_messages(payload: bytes, match: str) -> None:
    with pytest.raises(DecodeError, match=match):
        PgOutputDecoder().decode(payload)


def test_row_for_unknown_relation_fails() -> None:
    with pytest.raises(DecodeError, match="unknown relation"):
        PgOutputDecoder().decode(insert(99, ["1"]))


def test_column_count_mismatch_fails(decoder: PgOutputDecoder) -> None:
    with pytest.raises(DecodeError, match="tuple has 2 columns"):
        decoder.decode(insert(16384, ["1", "x"]))


def test_group_transactions_drops_incomplete_tail(decoder: PgOutputDecoder) -> None:
    raw = [
        begin(100, 1),
        insert(16384, ["1", "pending", "1.00", None, "x"]),
        commit(100, 120),
        begin(200, 2),
        insert(16384, ["2", "pending", "2.00", None, "x"]),
    ]
    txns = group_transactions([(i, decoder.decode(m)) for i, m in enumerate(raw)])
    assert len(txns) == 1
    assert txns[0].xid == 1 and txns[0].end_lsn == 120
    assert len(txns[0].changes) == 1


def test_group_transactions_rejects_change_outside_txn(decoder: PgOutputDecoder) -> None:
    msg = decoder.decode(insert(16384, ["1", "pending", "1.00", None, "x"]))
    with pytest.raises(DecodeError):
        group_transactions([(0, msg)])


def test_commit_timestamp_microseconds() -> None:
    ts = datetime(2026, 12, 9, 13, 37, 1, 123456, tzinfo=UTC)
    assert PgOutputDecoder().decode(commit(1, 2, ts)).commit_ts == ts
