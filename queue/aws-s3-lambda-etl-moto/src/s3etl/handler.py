"""AWS Lambda entry point: S3 ObjectCreated event -> validated, partitioned Parquet.

Flow per object:
1. Skip if the manifest says this exact version (ETag) was already processed
   (S3 notifications are delivered *at least once*).
2. Download, decompress, parse as text, validate row by row.
3. Write clean rows as Parquet, one file per ``order_date`` partition, under a
   deterministic key (same source -> same output key, so retries overwrite).
4. Write rejected rows to the quarantine bucket as JSON lines with a reason.
5. If an older version of the same source produced partitions that the new
   version no longer touches, delete them (corrected re-uploads replace data).
6. Write the manifest last: it is the commit marker.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

import boto3

from s3etl.config import Settings
from s3etl.events import S3Object, parse_s3_event
from s3etl.storage import (
    delete_keys,
    get_manifest,
    manifest_key,
    put_bytes,
    put_manifest,
    read_object,
    to_jsonl_bytes,
    to_parquet_bytes,
)
from s3etl.transform import SchemaError, read_records, validate_and_transform

logger = logging.getLogger("s3etl")
logger.setLevel(logging.INFO)


def _log(event: str, **fields: Any) -> None:
    """Structured (JSON) log line, the format CloudWatch Logs Insights queries best."""
    logger.info(json.dumps({"event": event, **fields}, default=str))


def _count_reasons(rejected: Any) -> dict[str, int]:
    if rejected.empty:
        return {}
    return {str(k): int(v) for k, v in rejected["reject_reason"].value_counts().items()}


def process_object(s3: Any, obj: S3Object, settings: Settings) -> dict[str, Any]:
    """Process one raw object and return a small result summary."""
    started = time.perf_counter()
    m_key = manifest_key(settings.manifest_prefix, obj.bucket, obj.key)
    payload, etag = read_object(s3, obj.bucket, obj.key)

    previous = get_manifest(s3, settings.curated_bucket, m_key)
    if previous and previous.get("etag") == etag:
        _log("skip_duplicate_event", key=obj.key, etag=etag)
        return {"key": obj.key, "status": "already_processed"}

    try:
        raw = read_records(payload, obj.fmt)
    except (SchemaError, ValueError) as exc:
        q_key = f"files/{obj.key}"
        put_bytes(s3, settings.quarantine_bucket, q_key, payload, "application/octet-stream")
        put_bytes(
            s3,
            settings.quarantine_bucket,
            f"{q_key}.error.json",
            json.dumps({"source": f"s3://{obj.bucket}/{obj.key}", "error": str(exc)}).encode(),
            "application/json",
        )
        _log("file_quarantined", key=obj.key, error=str(exc))
        return {"key": obj.key, "status": "quarantined", "error": str(exc)}

    clean, rejected = validate_and_transform(raw, source_key=obj.key)

    written: list[str] = []
    for order_date, part in clean.groupby("order_date", sort=True):
        out_key = f"{settings.curated_prefix}order_date={order_date}/{obj.stem}.parquet"
        put_bytes(
            s3, settings.curated_bucket, out_key, to_parquet_bytes(part), "application/x-parquet"
        )
        written.append(out_key)

    reject_key = None
    if not rejected.empty:
        reject_key = f"rows/{obj.key}.rejects.jsonl"
        put_bytes(
            s3,
            settings.quarantine_bucket,
            reject_key,
            to_jsonl_bytes(rejected),
            "application/x-ndjson",
        )

    stale: list[str] = []
    if previous:
        stale = sorted(set(previous.get("outputs", [])) - set(written))
        if stale:
            delete_keys(s3, settings.curated_bucket, stale)

    result = {
        "key": obj.key,
        "status": "processed",
        "etag": etag,
        "rows_in": int(len(raw)),
        "rows_valid": int(len(clean)),
        "rows_rejected": int(len(rejected)),
        "reject_reasons": _count_reasons(rejected),
        "outputs": written,
        "reject_file": reject_key,
        "stale_outputs_deleted": stale,
        "processed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    put_manifest(s3, settings.curated_bucket, m_key, result)
    _log("file_processed", **{k: result[k] for k in ("key", "rows_in", "rows_valid",
                                                    "rows_rejected", "duration_ms")})
    return result


def lambda_handler(
    event: dict[str, Any], context: Any = None, s3: Any = None
) -> dict[str, Any]:
    """Lambda handler. ``s3`` can be injected for tests; otherwise a boto3 client is created."""
    settings = Settings.from_env()
    s3 = s3 or boto3.client("s3")
    objects, skipped = parse_s3_event(event, prefix=settings.raw_prefix)
    results = [process_object(s3, obj, settings) for obj in objects]
    return {"processed": results, "skipped_keys": skipped}
