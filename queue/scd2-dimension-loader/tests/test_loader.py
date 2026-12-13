from datetime import date

import pytest
from conftest import D1, D2, D3, D4, snap

from scd2.loader import (
    OutOfOrderSnapshotError,
    SCD2Loader,
    SnapshotValidationError,
    as_of,
    history,
    parse_named_statements,
)

BASE = snap(
    ("C1", "Anna Müller", "anna@example.de", "Frankfurt am Main", "consumer"),
    ("C2", "Leon Weber", "leon@example.de", "Mainz", "corporate"),
)


def dim(con):
    return con.execute(
        "SELECT * FROM dim_customer ORDER BY customer_id, valid_from"
    ).df()


def test_initial_load_inserts_one_current_version_per_key(loader, con):
    r = loader.load_snapshot(BASE, D1)
    assert (r.status, r.new_keys, r.changed, r.unchanged) == ("loaded", 2, 0, 0)
    d = dim(con)
    assert len(d) == 2
    assert d["is_current"].all() and not d["is_deleted"].any()
    assert (d["valid_from"].dt.date == D1).all()
    assert (d["valid_to"].astype(str) == "9999-12-31").all()


def test_unchanged_snapshot_adds_no_versions(loader, con):
    loader.load_snapshot(BASE, D1)
    r = loader.load_snapshot(BASE, D2)
    assert r.unchanged == 2 and r.changed == 0
    assert len(dim(con)) == 2


def test_type2_change_expires_old_and_inserts_new_version(loader, con):
    loader.load_snapshot(BASE, D1)
    moved = BASE.copy()
    moved.loc[0, "city"] = "Darmstadt"
    r = loader.load_snapshot(moved, D2)
    assert r.changed == 1 and r.unchanged == 1
    h = history(con, "C1")
    assert list(h["city"]) == ["Frankfurt am Main", "Darmstadt"]
    assert list(h["is_current"]) == [False, True]
    assert h.loc[0, "valid_to"].date() == D2 == h.loc[1, "valid_from"].date()
    assert h["customer_sk"].is_unique


def test_type1_change_overwrites_all_versions_without_new_version(loader, con):
    loader.load_snapshot(BASE, D1)
    moved = BASE.copy()
    moved.loc[0, "city"] = "Darmstadt"
    loader.load_snapshot(moved, D2)
    fixed = moved.copy()
    fixed.loc[0, "name"] = "Anna Mueller-Schmidt"
    r = loader.load_snapshot(fixed, D3)
    assert r.type1_updates == 1 and r.changed == 0
    h = history(con, "C1")
    assert len(h) == 2
    assert set(h["name"]) == {"Anna Mueller-Schmidt"}


def test_whitespace_and_case_noise_is_not_a_change(loader, con):
    loader.load_snapshot(BASE, D1)
    noisy = BASE.copy()
    noisy.loc[0, "email"] = "  ANNA@example.de "
    noisy.loc[1, "city"] = " Mainz"
    r = loader.load_snapshot(noisy, D2)
    assert r.unchanged == 2 and r.changed == 0


def test_null_transitions_are_detected(loader, con):
    loader.load_snapshot(BASE, D1)
    s2 = BASE.copy()
    s2.loc[0, "email"] = None
    assert loader.load_snapshot(s2, D2).changed == 1
    s3 = s2.copy()
    s3.loc[0, "email"] = ""  # empty string is normalised to NULL -> no change
    assert loader.load_snapshot(s3, D3).changed == 0
    s4 = s3.copy()
    s4.loc[0, "email"] = "anna@example.de"
    assert loader.load_snapshot(s4, D4).changed == 1
    assert list(history(con, "C1")["email"].isna()) == [False, True, False]


def test_delete_creates_tombstone_and_reactivation_reopens(loader, con):
    loader.load_snapshot(BASE, D1)
    r2 = loader.load_snapshot(BASE.iloc[[1]], D2)
    assert r2.deleted == 1
    r3 = loader.load_snapshot(BASE.iloc[[1]], D3)
    assert r3.deleted == 0  # already deleted, nothing to do
    r4 = loader.load_snapshot(BASE, D4)
    assert r4.reactivated == 1
    h = history(con, "C1")
    assert list(h["is_deleted"]) == [False, True, False]
    assert list(h["is_current"]) == [False, False, True]
    assert as_of(con, D2)["customer_id"].tolist() == ["C2"]
    assert as_of(con, D2, include_deleted=True)["customer_id"].tolist() == ["C1", "C2"]
    assert as_of(con, D4)["customer_id"].tolist() == ["C1", "C2"]


def test_as_of_returns_version_valid_on_that_day(loader, con):
    loader.load_snapshot(BASE, D1)
    moved = BASE.copy()
    moved.loc[1, "segment"] = "premium"
    loader.load_snapshot(moved, D3)
    assert as_of(con, D2).set_index("customer_id").loc["C2", "segment"] == "corporate"
    assert as_of(con, D3).set_index("customer_id").loc["C2", "segment"] == "premium"
    assert as_of(con, date(2026, 2, 28)).empty


def test_reloading_same_date_is_idempotent(loader, con):
    loader.load_snapshot(BASE, D1)
    before = dim(con)
    r = loader.load_snapshot(BASE, D1)
    assert r.status == "skipped"
    assert dim(con).equals(before)
    assert con.execute("SELECT count(*) FROM load_audit").fetchone()[0] == 1


def test_out_of_order_snapshot_is_rejected(loader):
    loader.load_snapshot(BASE, D2)
    with pytest.raises(OutOfOrderSnapshotError):
        loader.load_snapshot(BASE, D1)


@pytest.mark.parametrize(
    "bad, message",
    [
        (BASE.drop(columns=["city"]), "missing columns"),
        (snap(("C1", "A", None, None, None), ("C1", "B", None, None, None)), "duplicate"),
        (snap((None, "A", None, None, None)), "customer_id"),
        (snap((" ", "A", None, None, None)), "customer_id"),
        (snap(("C1", None, None, None, None)), "name"),
    ],
)
def test_invalid_snapshots_are_rejected_before_loading(loader, con, bad, message):
    with pytest.raises(SnapshotValidationError, match=message):
        loader.load_snapshot(bad, D1)
    assert con.execute("SELECT count(*) FROM dim_customer").fetchone()[0] == 0


def test_failed_merge_rolls_back_everything(loader, con):
    loader.load_snapshot(BASE, D1)
    before = dim(con)
    loader._steps["expire"] = "SELECT * FROM table_that_does_not_exist"
    moved = BASE.copy()
    moved.loc[0, "city"] = "Hanau"
    with pytest.raises(Exception, match="table_that_does_not_exist"):
        loader.load_snapshot(moved, D2)
    assert dim(con).equals(before)
    assert loader.loaded_dates() == [D1]


def test_loader_survives_reconnect_to_file_db(tmp_path):
    import duckdb

    path = str(tmp_path / "wh.duckdb")
    with duckdb.connect(path) as c:
        SCD2Loader(c).load_snapshot(BASE, D1)
    with duckdb.connect(path) as c:
        loader = SCD2Loader(c)  # DDL is idempotent
        assert loader.load_snapshot(BASE, D1).status == "skipped"
        moved = BASE.copy()
        moved.loc[0, "segment"] = "premium"
        assert loader.load_snapshot(moved, D2).changed == 1
        assert c.execute("SELECT max(customer_sk) FROM dim_customer").fetchone()[0] == 3


def test_parse_named_statements():
    sql = "-- header\n-- name: a\n-- comment\nSELECT 1;\n\n-- name: b\nSELECT\n  2;\n"
    assert parse_named_statements(sql) == {"a": "SELECT 1", "b": "SELECT\n  2"}
