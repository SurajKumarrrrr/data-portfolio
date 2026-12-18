"""Run the whole event-driven pipeline locally against moto's in-memory S3.

Scenario:
1. Stores upload a week of POS exports; every upload fires an S3 event -> handler.
2. 20% of events are delivered a second time (S3 is at-least-once) -> must be no-ops.
3. One store re-uploads a corrected file -> output is replaced, not duplicated.
4. The curated zone is read back with pyarrow and checked for duplicates.

Usage: ``python -m s3etl.simulate --out reports``
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from moto import mock_aws

from s3etl.config import Settings
from s3etl.events import make_s3_event
from s3etl.generate import generate_files, serialise
from s3etl.handler import lambda_handler
from s3etl.storage import read_object
from s3etl.transform import REQUIRED_COLUMNS, read_records, validate_and_transform

REGION = "eu-central-1"


def create_buckets(s3: Any, settings: Settings) -> None:
    for b in (settings.raw_bucket, settings.curated_bucket, settings.quarantine_bucket):
        s3.create_bucket(Bucket=b, CreateBucketConfiguration={"LocationConstraint": REGION})


def upload_and_trigger(s3: Any, bucket: str, key: str, body: bytes) -> tuple[dict, dict]:
    """Put an object, then invoke the handler with the event S3 would send."""
    resp = s3.put_object(Bucket=bucket, Key=key, Body=body)
    event = make_s3_event(bucket, key, size=len(body), etag=resp["ETag"])
    return event, lambda_handler(event, s3=s3)


def corrected_export(s3: Any, settings: Settings, key: str) -> bytes:
    """Build the 'corrected' version of a raw file: only valid rows of its main business day."""
    payload, _ = read_object(s3, settings.raw_bucket, key)
    fmt = key.removesuffix(".gz").rsplit(".", 1)[-1]
    clean, _ = validate_and_transform(read_records(payload, fmt), source_key=key)
    main_day = clean["order_date"].mode().iloc[0]
    fixed = clean[clean["order_date"] == main_day].copy()
    fixed["ordered_at"] = fixed["ordered_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fixed["unit_price"] = fixed["unit_price"].map(lambda p: f"{p:.2f}")
    fixed = fixed[REQUIRED_COLUMNS].astype(str)
    return serialise(fixed, key.split(".", 1)[1])


def read_curated(s3: Any, settings: Settings) -> pd.DataFrame:
    """Read every Parquet file in the curated zone into one DataFrame."""
    frames = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=settings.curated_bucket, Prefix=settings.curated_prefix):
        for obj in page.get("Contents", []):
            body = s3.get_object(Bucket=settings.curated_bucket, Key=obj["Key"])["Body"].read()
            frames.append(pq.read_table(io.BytesIO(body)).to_pandas())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(seed: int = 42, n_days: int = 7, replay_share: float = 0.2) -> dict[str, Any]:
    os.environ.setdefault("AWS_DEFAULT_REGION", REGION)
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        os.environ.setdefault(var, "testing")
    settings = Settings.from_env()
    files = generate_files(n_days=n_days, seed=seed)

    with mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        create_buckets(s3, settings)

        t0 = time.perf_counter()
        events, results = [], []
        for f in files:
            event, out = upload_and_trigger(s3, settings.raw_bucket, f.key, f.body)
            events.append(event)
            results.extend(out["processed"])
        first_pass_s = time.perf_counter() - t0

        rng = np.random.default_rng(seed)
        replay_idx = rng.choice(len(events), size=int(len(events) * replay_share), replace=False)
        replay = [lambda_handler(events[i], s3=s3)["processed"][0] for i in replay_idx]

        # A store fixes its export: defects removed, late rows moved to the right day's file.
        fix_key = next(
            r["key"]
            for r in results
            if r.get("rows_rejected", 0) > 0 and len(r.get("outputs", [])) > 1
        )
        fixed_body = corrected_export(s3, settings, fix_key)
        _, fix_out = upload_and_trigger(s3, settings.raw_bucket, fix_key, fixed_body)
        fix_result = fix_out["processed"][0]

        curated = read_curated(s3, settings)
        n_quarantine = s3.list_objects_v2(Bucket=settings.quarantine_bucket).get("KeyCount", 0)
        n_parquet = s3.list_objects_v2(
            Bucket=settings.curated_bucket, Prefix=settings.curated_prefix
        ).get("KeyCount", 0)

    processed = [r for r in results if r["status"] == "processed"]
    reasons: Counter[str] = Counter()
    for r in processed:
        reasons.update(r["reject_reasons"])
    by_day = curated.groupby("order_date")["revenue_eur"].sum().round(2)

    return {
        "data": "synthetic (seeded generator, not real sales)",
        "seed": seed,
        "files_uploaded": len(files),
        "files_processed": len(processed),
        "files_quarantined": sum(r["status"] == "quarantined" for r in results),
        "rows_in": sum(r["rows_in"] for r in processed),
        "rows_valid_first_pass": sum(r["rows_valid"] for r in processed),
        "rows_rejected": sum(r["rows_rejected"] for r in processed),
        "reject_reasons": dict(sorted(reasons.items())),
        "first_pass_seconds": round(first_pass_s, 2),
        "median_invocation_ms": float(np.median([r["duration_ms"] for r in processed])),
        "replayed_events": len(replay),
        "replays_skipped_as_duplicate": sum(r["status"] == "already_processed" for r in replay),
        "corrected_reupload": {
            "key": fix_key,
            "rows_valid": fix_result["rows_valid"],
            "stale_outputs_deleted": len(fix_result["stale_outputs_deleted"]),
        },
        "curated_parquet_files": n_parquet,
        "quarantine_objects": n_quarantine,
        "curated_rows": int(len(curated)),
        "curated_duplicate_order_lines": int(
            curated.duplicated(subset=["order_id", "line_no"]).sum()
        ),
        "partitions": int(curated["order_date"].nunique()),
        "revenue_eur_by_order_date": {str(k): float(v) for k, v in by_day.items()},
        "revenue_eur_total": round(float(curated["revenue_eur"].sum()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    summary = run(seed=args.seed, n_days=args.days)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
