import json
from datetime import date

import pyarrow as pa
from deltalake import DeltaTable

from lakehouse import silver
from lakehouse.bronze import BRONZE_SCHEMA
from lakehouse.config import read_df


def event(order_id="O1", status="created", event_ts="2026-11-01T10:00:00Z", **extra):
    base = {
        "order_id": order_id, "customer_id": "C1", "category": "books", "country": "DE",
        "quantity": 2, "unit_price": 10.0, "status": status,
        "order_ts": "2026-11-01T09:00:00Z", "event_ts": event_ts,
    }
    base.update(extra)
    return base


def bronze_table(records, day=date(2026, 11, 1)):
    raws = [r if isinstance(r, str) else json.dumps(r) for r in records]
    n = len(raws)
    return pa.table({
        "raw": raws,
        "_line_no": list(range(1, n + 1)),
        "_source_file": ["f.jsonl"] * n,
        "_batch_date": [day] * n,
        "_ingested_at": [pa.scalar(0, pa.timestamp("us", tz="UTC")).as_py()] * n,
    }, schema=BRONZE_SCHEMA)


def test_validation_reasons():
    assert silver._validate(event()) is None
    assert silver._validate(event(customer_id=None)) == "missing:customer_id"
    assert silver._validate(event(status="lost_in_space")) == "unknown_status"
    assert silver._validate(event(quantity=-1)) == "non_positive_quantity"
    assert silver._validate(event(unit_price="n/a")) == "non_numeric"
    assert silver._validate(event(discount_pct=1.5)) == "discount_out_of_range"


def test_parse_splits_good_and_bad():
    good, bad, stats = silver.parse_bronze(bronze_table([event(), "{broken", event(quantity=0)]))
    assert len(good) == 1
    assert sorted(bad["reason"]) == ["malformed_json", "non_positive_quantity"]
    assert (stats.malformed, stats.invalid) == (1, 1)


def test_dedupe_keeps_latest_event():
    good, _, _ = silver.parse_bronze(bronze_table([
        event(status="paid", event_ts="2026-11-01T12:00:00Z"),
        event(status="created", event_ts="2026-11-01T10:00:00Z"),
        event(status="paid", event_ts="2026-11-01T12:00:00Z"),
    ]))
    latest, dropped = silver.dedupe_latest(good)
    assert dropped == 2
    assert latest.iloc[0]["status"] == "paid"


def test_merge_upserts_and_ignores_stale_events(tmp_path):
    s, q = tmp_path / "silver", tmp_path / "quarantine"
    silver.process_batch(bronze_table([event("O1"), event("O2")]), s, q)

    day2 = bronze_table([
        event("O1", status="shipped", event_ts="2026-11-02T08:00:00Z"),   # newer -> update
        event("O2", status="cancelled", event_ts="2026-10-31T08:00:00Z"),  # older -> ignore
        event("O3"),                                                       # new -> insert
    ], day=date(2026, 11, 2))
    stats = silver.process_batch(day2, s, q)

    assert (stats.inserted, stats.updated, stats.skipped_stale) == (1, 1, 1)
    df = read_df(s).set_index("order_id")
    assert df.loc["O1", "status"] == "shipped"
    assert df.loc["O2", "status"] == "created"
    assert len(df) == 3


def test_schema_evolution_adds_optional_columns(tmp_path):
    s, q = tmp_path / "silver", tmp_path / "quarantine"
    silver.process_batch(bronze_table([event("O1")]), s, q)
    assert "coupon_code" not in DeltaTable(s).schema().to_arrow().names

    stats = silver.process_batch(
        bronze_table([event("O2", coupon_code="WINTER10", discount_pct=0.1)]), s, q
    )
    assert stats.schema_evolved
    df = read_df(s).set_index("order_id")
    assert df.loc["O2", "coupon_code"] == "WINTER10"
    assert df["coupon_code"].isna().loc["O1"]


def test_quarantine_table_gets_bad_rows(tmp_path):
    s, q = tmp_path / "silver", tmp_path / "quarantine"
    silver.process_batch(bronze_table([event(), "nope"]), s, q)
    assert read_df(q)["reason"].tolist() == ["malformed_json"]
