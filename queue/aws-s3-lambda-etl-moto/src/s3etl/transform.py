"""Pure validation and transformation logic (no AWS calls, easy to unit test)."""

from __future__ import annotations

import io
import json

import pandas as pd

REQUIRED_COLUMNS = [
    "order_id",
    "line_no",
    "store_id",
    "sku",
    "quantity",
    "unit_price",
    "currency",
    "ordered_at",
]

# Fixed reference rates (EUR per 1 unit of currency). A production job would read
# daily ECB rates from a reference table; fixed values keep the demo deterministic.
EUR_RATES: dict[str, float] = {"EUR": 1.0, "USD": 0.92, "GBP": 1.17, "CHF": 1.05}

OUTPUT_COLUMNS = [
    "order_id",
    "line_no",
    "store_id",
    "sku",
    "quantity",
    "unit_price",
    "currency",
    "unit_price_eur",
    "revenue_eur",
    "ordered_at",
    "order_date",
    "source_key",
]


class SchemaError(ValueError):
    """Raised when a file is structurally unusable (e.g. required columns missing)."""


def read_records(payload: bytes, fmt: str) -> pd.DataFrame:
    """Parse CSV or JSON-lines bytes into an all-string DataFrame.

    Everything is read as text first so that bad values become row-level rejects
    instead of crashing the parser or being silently coerced.
    """
    if fmt == "csv":
        df = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)
    elif fmt == "jsonl":
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows).astype("string").fillna("").astype(str)
    else:
        raise SchemaError(f"unsupported format: {fmt}")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing required columns: {missing}")
    return df[REQUIRED_COLUMNS].apply(lambda s: s.str.strip())


def validate_and_transform(
    raw: pd.DataFrame, source_key: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split raw rows into (clean, rejected).

    Each rejected row gets the *first* failing rule in ``reject_reason``. Clean rows
    are typed, converted to EUR and enriched with ``order_date`` for partitioning.
    """
    df = raw.copy().reset_index(drop=True)
    reason = pd.Series("", index=df.index, dtype=object)

    def flag(mask: pd.Series, label: str) -> None:
        reason.loc[mask & (reason == "")] = label

    blank = df[REQUIRED_COLUMNS].eq("").any(axis=1)
    flag(blank, "missing_value")

    line_no = pd.to_numeric(df["line_no"], errors="coerce")
    flag(line_no.isna() | (line_no < 1) | (line_no % 1 != 0), "bad_line_no")

    flag(~df["store_id"].str.fullmatch(r"ST\d{3}"), "bad_store_id")

    qty = pd.to_numeric(df["quantity"], errors="coerce")
    flag(qty.isna() | (qty <= 0) | (qty % 1 != 0), "bad_quantity")

    price = pd.to_numeric(df["unit_price"], errors="coerce")
    flag(price.isna() | (price < 0), "bad_price")

    currency = df["currency"].str.upper()
    flag(~currency.isin(list(EUR_RATES)), "unknown_currency")

    ts = pd.to_datetime(df["ordered_at"], errors="coerce", utc=True, format="ISO8601")
    flag(ts.isna(), "bad_timestamp")

    # Duplicates are only judged among otherwise-valid rows: keep the first occurrence.
    valid_so_far = reason == ""
    dup = df[valid_so_far].duplicated(subset=["order_id", "line_no"], keep="first")
    flag(dup.reindex(df.index, fill_value=False), "duplicate")

    ok = reason == ""
    rejected = raw.reset_index(drop=True).loc[~ok].copy()
    rejected["reject_reason"] = reason[~ok]
    rejected["source_key"] = source_key

    clean = pd.DataFrame(
        {
            "order_id": df.loc[ok, "order_id"],
            "line_no": line_no[ok].astype("int32"),
            "store_id": df.loc[ok, "store_id"],
            "sku": df.loc[ok, "sku"],
            "quantity": qty[ok].astype("int32"),
            "unit_price": price[ok].astype("float64"),
            "currency": currency[ok],
        }
    )
    clean["unit_price_eur"] = (clean["unit_price"] * clean["currency"].map(EUR_RATES)).round(4)
    clean["revenue_eur"] = (clean["unit_price_eur"] * clean["quantity"]).round(2)
    clean["ordered_at"] = ts[ok]
    clean["order_date"] = clean["ordered_at"].dt.strftime("%Y-%m-%d")
    clean["source_key"] = source_key
    return clean[OUTPUT_COLUMNS].reset_index(drop=True), rejected.reset_index(drop=True)
