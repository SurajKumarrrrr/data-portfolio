import gzip
import io
import json

import pyarrow.parquet as pq

from s3etl.events import make_s3_event
from s3etl.handler import lambda_handler

HEADER = "order_id,line_no,store_id,sku,quantity,unit_price,currency,ordered_at\n"
DAY1 = "O1,1,ST001,SKU-1,2,10.00,EUR,2026-12-01T10:00:00Z\n"
DAY0_LATE = "O0,1,ST001,SKU-9,1,5.00,EUR,2026-11-30T21:00:00Z\n"
BAD = "O2,1,ST001,SKU-2,-1,10.00,EUR,2026-12-01T11:00:00Z\n"
KEY = "incoming/orders/2026-12-01/ST001_20261201.csv"


def _upload(s3, settings, key, body: bytes):
    resp = s3.put_object(Bucket=settings.raw_bucket, Key=key, Body=body)
    event = make_s3_event(settings.raw_bucket, key, len(body), resp["ETag"])
    return lambda_handler(event, s3=s3)


def _keys(s3, bucket, prefix=""):
    return sorted(o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get(
        "Contents", []))


def _read_parquet(s3, bucket, key):
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pq.read_table(io.BytesIO(body)).to_pandas()


def test_end_to_end_partitions_and_quarantine(s3, settings):
    out = _upload(s3, settings, KEY, (HEADER + DAY1 + DAY0_LATE + BAD).encode())
    result = out["processed"][0]
    assert result["status"] == "processed"
    assert (result["rows_in"], result["rows_valid"], result["rows_rejected"]) == (3, 2, 1)
    assert _keys(s3, settings.curated_bucket, "orders/") == [
        "orders/order_date=2026-11-30/ST001_20261201.parquet",
        "orders/order_date=2026-12-01/ST001_20261201.parquet",
    ]
    df = _read_parquet(s3, settings.curated_bucket, result["outputs"][1])
    assert df["order_id"].tolist() == ["O1"] and df["revenue_eur"].iloc[0] == 20.0
    rejects = s3.get_object(Bucket=settings.quarantine_bucket, Key=result["reject_file"])
    line = json.loads(rejects["Body"].read().decode().splitlines()[0])
    assert line["reject_reason"] == "bad_quantity" and line["order_id"] == "O2"


def test_duplicate_event_is_a_noop(s3, settings):
    body = (HEADER + DAY1).encode()
    resp = s3.put_object(Bucket=settings.raw_bucket, Key=KEY, Body=body)
    event = make_s3_event(settings.raw_bucket, KEY, len(body), resp["ETag"])
    first = lambda_handler(event, s3=s3)["processed"][0]
    second = lambda_handler(event, s3=s3)["processed"][0]
    assert first["status"] == "processed"
    assert second == {"key": KEY, "status": "already_processed"}


def test_reupload_replaces_output_and_deletes_stale_partition(s3, settings):
    _upload(s3, settings, KEY, (HEADER + DAY1 + DAY0_LATE).encode())
    out = _upload(s3, settings, KEY, (HEADER + DAY1).encode())["processed"][0]
    assert out["stale_outputs_deleted"] == [
        "orders/order_date=2026-11-30/ST001_20261201.parquet"
    ]
    assert _keys(s3, settings.curated_bucket, "orders/") == [
        "orders/order_date=2026-12-01/ST001_20261201.parquet"
    ]
    manifest_keys = _keys(s3, settings.curated_bucket, "_manifests/")
    assert len(manifest_keys) == 1


def test_schema_drift_quarantines_whole_file(s3, settings):
    key = "incoming/orders/2026-12-01/ST008.csv"
    out = _upload(s3, settings, key, (HEADER.replace("quantity", "qty") + DAY1).encode())
    assert out["processed"][0]["status"] == "quarantined"
    assert _keys(s3, settings.quarantine_bucket) == [f"files/{key}", f"files/{key}.error.json"]
    assert _keys(s3, settings.curated_bucket) == []


def test_gzip_jsonl_and_url_encoded_key(s3, settings):
    row = dict(zip(HEADER.strip().split(","), DAY1.strip().split(","), strict=True))
    key = "incoming/orders/2026-12-01/manual export ST001.jsonl.gz"
    out = _upload(s3, settings, key, gzip.compress(json.dumps(row).encode()))
    result = out["processed"][0]
    assert result["rows_valid"] == 1
    assert result["outputs"] == ["orders/order_date=2026-12-01/manual export ST001.parquet"]


def test_unrelated_keys_are_skipped(s3, settings):
    out = lambda_handler(make_s3_event(settings.raw_bucket, "logs/x.csv"), s3=s3)
    assert out == {"processed": [], "skipped_keys": ["logs/x.csv"]}


def test_settings_from_env(monkeypatch, s3):
    monkeypatch.setenv("ETL_CURATED_BUCKET", "custom-curated")
    s3.create_bucket(
        Bucket="custom-curated",
        CreateBucketConfiguration={"LocationConstraint": "eu-central-1"},
    )
    s3.put_object(Bucket="retail-raw", Key=KEY, Body=(HEADER + DAY1).encode())
    lambda_handler(make_s3_event("retail-raw", KEY), s3=s3)
    assert _keys(s3, "custom-curated", "orders/")
