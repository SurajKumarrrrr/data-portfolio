from decimal import Decimal

import pytest

from cdc.pgoutput import PgOutputDecoder, Transaction, group_transactions
from cdc.sink import DuckDBSink, duckdb_type
from pgproto import ORDERS_COLUMNS, begin, commit, delete, insert, relation, truncate, update

REL = relation(1, "orders", ORDERS_COLUMNS)
T0 = "2026-01-05 08:00:00+00"


def txns_from(*batches: list[bytes], start_lsn: int = 1000) -> list[Transaction]:
    """Each inner list is one transaction's row messages; LSNs increase monotonically."""
    d = PgOutputDecoder()
    msgs = [(0, d.decode(REL))]
    lsn = start_lsn
    for i, rows in enumerate(batches):
        msgs.append((lsn, d.decode(begin(lsn, 500 + i))))
        msgs.extend((lsn, d.decode(r)) for r in rows)
        msgs.append((lsn, d.decode(commit(lsn, lsn + 10))))
        lsn += 100
    return group_transactions(msgs)


@pytest.fixture
def sink() -> DuckDBSink:
    s = DuckDBSink(":memory:", slot="test")
    yield s
    s.close()


def rows(sink: DuckDBSink) -> list[tuple]:
    return sink.con.execute(
        "SELECT order_id, status, amount_eur, notes FROM mirror.orders ORDER BY order_id"
    ).fetchall()


@pytest.mark.parametrize(
    ("oid", "typmod", "expected"),
    [
        (20, -1, "BIGINT"),
        (1700, ((10 << 16) | 2) + 4, "DECIMAL(10,2)"),
        (1700, -1, "DOUBLE"),
        (1184, -1, "TIMESTAMPTZ"),
        (600, -1, "VARCHAR"),  # point -> unknown -> text
    ],
)
def test_type_mapping(oid: int, typmod: int, expected: str) -> None:
    assert duckdb_type(oid, typmod) == expected


def test_insert_update_delete(sink: DuckDBSink) -> None:
    txns = txns_from(
        [
            insert(1, ["1", "pending", "12.50", None, T0]),
            insert(1, ["2", "pending", "99.99", "note", T0]),
        ],
        [update(1, ["1", "paid", "12.50", None, T0])],
        [delete(1, ["2", None, None, None, None])],
    )
    result = sink.apply(txns)
    assert (result.transactions, result.changes) == (3, 4)
    assert rows(sink) == [(1, "paid", Decimal("12.50"), None)]
    assert sink.checkpoint() == txns[-1].end_lsn
    ops = sink.con.execute("SELECT op FROM cdc.changelog ORDER BY commit_lsn, seq").fetchall()
    assert [o[0] for o in ops] == ["insert", "insert", "update", "delete"]


def test_replay_is_skipped_by_checkpoint(sink: DuckDBSink) -> None:
    txns = txns_from([insert(1, ["1", "pending", "1.00", None, T0])], [
        update(1, ["1", "paid", "1.00", None, T0])
    ])
    sink.apply(txns[:1])
    again = sink.apply(txns)  # crash before slot advance -> whole batch is re-delivered
    assert again.skipped_transactions == 1 and again.transactions == 1
    assert sink.con.execute("SELECT count(*) FROM cdc.changelog").fetchone()[0] == 2
    assert rows(sink) == [(1, "paid", Decimal("1.00"), None)]


def test_unchanged_toast_keeps_existing_value(sink: DuckDBSink) -> None:
    big = "x" * 5000
    sink.apply(
        txns_from(
            [insert(1, ["1", "pending", "1.00", big, T0])],
            [update(1, ["1", "paid", "1.00", ..., T0])],
        )
    )
    assert rows(sink)[0][1:] == ("paid", Decimal("1.00"), big)


def test_primary_key_change_uses_old_key(sink: DuckDBSink) -> None:
    sink.apply(
        txns_from(
            [insert(1, ["1", "pending", "1.00", None, T0])],
            [update(1, ["5", "pending", "1.00", None, T0], old=["1", None, None, None, None])],
        )
    )
    assert [r[0] for r in rows(sink)] == [5]


def test_schema_evolution_adds_column(sink: DuckDBSink) -> None:
    sink.apply(txns_from([insert(1, ["1", "pending", "1.00", None, T0])]))
    d = PgOutputDecoder()
    new_rel = relation(1, "orders", [*ORDERS_COLUMNS, ("sales_channel", 25, -1, False)])
    msgs = [
        (0, d.decode(begin(5000, 9))),
        (0, d.decode(new_rel)),
        (0, d.decode(insert(1, ["2", "pending", "2.00", None, T0, "app"]))),
        (0, d.decode(commit(5000, 5010))),
    ]
    sink.apply(group_transactions(msgs))
    got = sink.con.execute(
        "SELECT order_id, sales_channel FROM mirror.orders ORDER BY order_id"
    ).fetchall()
    assert got == [(1, None), (2, "app")]


def test_truncate_clears_mirror_but_keeps_history(sink: DuckDBSink) -> None:
    sink.apply(txns_from([insert(1, ["1", "pending", "1.00", None, T0])], [truncate([1])]))
    assert rows(sink) == []
    assert sink.con.execute("SELECT count(*) FROM cdc.changelog").fetchone()[0] == 2


def test_failed_batch_rolls_back_data_and_checkpoint(sink: DuckDBSink) -> None:
    bad = txns_from([insert(1, ["1", "pending", "not-a-number", None, T0])])
    with pytest.raises(Exception, match="(?i)conver|cast"):
        sink.apply(bad)
    assert sink.checkpoint() == 0
    assert sink.con.execute("SELECT count(*) FROM cdc.changelog").fetchone()[0] == 0
    # the sink is still usable afterwards
    sink.apply(txns_from([insert(1, ["1", "pending", "1.00", None, T0])]))
    assert len(rows(sink)) == 1


def test_boolean_text_values(sink: DuckDBSink) -> None:
    d = PgOutputDecoder()
    rel = relation(2, "customers", [("customer_id", 20, -1, True), ("is_business", 16, -1, False)])
    msgs = [
        (0, d.decode(begin(10, 1))),
        (0, d.decode(rel)),
        (0, d.decode(insert(2, ["1", "t"]))),
        (0, d.decode(insert(2, ["2", "f"]))),
        (0, d.decode(commit(10, 20))),
    ]
    sink.apply(group_transactions(msgs))
    got = sink.con.execute("SELECT is_business FROM mirror.customers ORDER BY 1").fetchall()
    assert got == [(False,), (True,)]
