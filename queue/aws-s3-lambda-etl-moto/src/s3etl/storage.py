"""Thin S3 I/O helpers: read raw objects, write Parquet/JSONL, manage manifests."""

from __future__ import annotations

import gzip
import io
import json
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError


def read_object(s3: Any, bucket: str, key: str) -> tuple[bytes, str]:
    """Download an object and return (decompressed bytes, ETag)."""
    resp = s3.get_object(Bucket=bucket, Key=key)
    body = resp["Body"].read()
    if key.endswith(".gz"):
        body = gzip.decompress(body)
    return body, resp["ETag"].strip('"')


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to Snappy-compressed Parquet bytes."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    return buf.getvalue()


def put_bytes(s3: Any, bucket: str, key: str, data: bytes, content_type: str) -> None:
    s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)


def to_jsonl_bytes(df: pd.DataFrame) -> bytes:
    return df.to_json(orient="records", lines=True, force_ascii=False).encode("utf-8")


def manifest_key(manifest_prefix: str, source_bucket: str, source_key: str) -> str:
    """One manifest per *source object* (not per version), so re-uploads can replace output."""
    return f"{manifest_prefix}{source_bucket}/{source_key}.json"


def get_manifest(s3: Any, bucket: str, key: str) -> dict[str, Any] | None:
    """Return the stored manifest, or ``None`` if the source was never processed."""
    try:
        resp = s3.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404"}:
            return None
        raise
    return json.loads(resp["Body"].read())


def put_manifest(s3: Any, bucket: str, key: str, manifest: dict[str, Any]) -> None:
    put_bytes(s3, bucket, key, json.dumps(manifest, indent=2).encode(), "application/json")


def delete_keys(s3: Any, bucket: str, keys: list[str]) -> None:
    """Delete objects in batches of 1000 (the S3 DeleteObjects limit)."""
    for i in range(0, len(keys), 1000):
        chunk = keys[i : i + 1000]
        s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in chunk]})
