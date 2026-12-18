import json

import pandas as pd
import pytest

from s3etl.transform import (
    OUTPUT_COLUMNS,
    SchemaError,
    read_records,
    validate_and_transform,
)

HEADER = "order_id,line_no,store_id,sku,quantity,unit_price,currency,ordered_at\n"
GOOD = "O1,1,ST001,SKU-1,2,10.00,EUR,2026-12-01T10:00:00Z\n"


def _csv(*lines: str) -> pd.DataFrame:
    return read_records((HEADER + "".join(lines)).encode(), "csv")


def test_valid_row_is_typed_and_converted():
    clean, rejected = validate_and_transform(
        _csv(GOOD, "O2,1,ST002,SKU-2,3,10.00,usd,2026-12-01T23:30:00+00:00\n"), "k"
    )
    assert rejected.empty
    assert list(clean.columns) == OUTPUT_COLUMNS
    assert clean["revenue_eur"].tolist() == [20.0, 27.6]  # 3 * 10 USD * 0.92
    assert clean["currency"].tolist() == ["EUR", "USD"]
    assert str(clean["ordered_at"].dt.tz) == "UTC"
    assert clean["order_date"].tolist() == ["2026-12-01", "2026-12-01"]
    assert clean["quantity"].dtype == "int32"


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("O1,1,ST001,,2,10.00,EUR,2026-12-01T10:00:00Z\n", "missing_value"),
        ("O1,0,ST001,SKU-1,2,10.00,EUR,2026-12-01T10:00:00Z\n", "bad_line_no"),
        ("O1,1,store1,SKU-1,2,10.00,EUR,2026-12-01T10:00:00Z\n", "bad_store_id"),
        ("O1,1,ST001,SKU-1,-1,10.00,EUR,2026-12-01T10:00:00Z\n", "bad_quantity"),
        ("O1,1,ST001,SKU-1,1.5,10.00,EUR,2026-12-01T10:00:00Z\n", "bad_quantity"),
        ('O1,1,ST001,SKU-1,2,"12,99",EUR,2026-12-01T10:00:00Z\n', "bad_price"),
        ("O1,1,ST001,SKU-1,2,10.00,XXX,2026-12-01T10:00:00Z\n", "unknown_currency"),
        ("O1,1,ST001,SKU-1,2,10.00,EUR,31/12/2026 25:61\n", "bad_timestamp"),
    ],
)
def test_reject_rules(line: str, reason: str):
    clean, rejected = validate_and_transform(_csv(line), "src.csv")
    assert clean.empty
    assert rejected["reject_reason"].tolist() == [reason]
    assert rejected["source_key"].tolist() == ["src.csv"]


def test_duplicate_keeps_first_and_ignores_invalid_twins():
    bad_twin = "O1,1,ST001,SKU-1,-5,10.00,EUR,2026-12-01T10:00:00Z\n"
    clean, rejected = validate_and_transform(_csv(bad_twin, GOOD, GOOD), "k")
    assert len(clean) == 1
    assert rejected["reject_reason"].tolist() == ["bad_quantity", "duplicate"]


def test_missing_column_raises_schema_error():
    with pytest.raises(SchemaError, match="quantity"):
        read_records(HEADER.replace("quantity", "qty").encode() + GOOD.encode(), "csv")


def test_jsonl_and_header_normalisation():
    row = {
        "Order_ID": "O1", "line_no": 1, "store_id": "ST001", "sku": " SKU-1 ",
        "quantity": 2, "unit_price": 1.5, "currency": "EUR",
        "ordered_at": "2026-12-01T10:00:00Z", "extra": "ignored",
    }
    df = read_records((json.dumps(row) + "\n\n").encode(), "jsonl")
    assert "extra" not in df.columns
    assert df.loc[0, "sku"] == "SKU-1"
    clean, rejected = validate_and_transform(df, "k")
    assert rejected.empty and clean["revenue_eur"].iloc[0] == 3.0


def test_unsupported_format():
    with pytest.raises(SchemaError):
        read_records(b"x", "xml")
