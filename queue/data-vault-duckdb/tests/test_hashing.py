import duckdb
import pytest

from datavault.hashing import (
    UNKNOWN_KEY,
    hash_key,
    hashdiff,
    normalize_key,
    sql_hash_key,
    sql_hashdiff,
    sql_normalize_key,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("c0001", "C0001"), ("  C0001 ", "C0001"), ("", UNKNOWN_KEY), ("   ", UNKNOWN_KEY),
     (None, UNKNOWN_KEY), (42, "42")],
)
def test_normalize_key(raw, expected):
    assert normalize_key(raw) == expected


def test_hash_key_is_insensitive_to_case_and_whitespace():
    assert hash_key(" c0001") == hash_key("C0001")
    assert len(hash_key("C0001")) == 32


def test_composite_key_delimiter_prevents_collisions():
    assert hash_key("AB", "C") != hash_key("A", "BC")


def test_hashdiff_is_case_sensitive_but_trims():
    assert hashdiff("a@x.de", "Mainz") == hashdiff(" a@x.de ", "Mainz")
    assert hashdiff("a@x.de") != hashdiff("A@x.de")
    assert hashdiff(None, "x") == hashdiff("", "x")


@pytest.mark.parametrize(
    "values",
    [("c0001",), (" O000001 ", "c0002"), (None,), ("", "P001")],
)
def test_sql_and_python_hash_keys_agree(values):
    con = duckdb.connect()
    cols = [f"c{i}" for i in range(len(values))]
    select = ", ".join(f"CAST(? AS VARCHAR) AS {c}" for c in cols)
    norm = ", ".join(f"{sql_normalize_key(c)} AS {c}" for c in cols)
    sql = f"SELECT {sql_hash_key(cols)} FROM (SELECT {norm} FROM (SELECT {select}))"
    assert con.execute(sql, list(values)).fetchall()[0][0] == hash_key(*values)


def test_sql_and_python_hashdiff_agree():
    con = duckdb.connect()
    values = ["Anna Weber", " anna@example.de", None, "consumer"]
    select = ", ".join(f"CAST(? AS VARCHAR) AS a{i}" for i in range(len(values)))
    sql = f"SELECT {sql_hashdiff([f'a{i}' for i in range(len(values))])} FROM (SELECT {select})"
    assert con.execute(sql, values).fetchall()[0][0] == hashdiff(*values)
