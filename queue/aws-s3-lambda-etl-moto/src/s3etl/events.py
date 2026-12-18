"""Parsing of S3 ``ObjectCreated`` notification events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote_plus

SUPPORTED_SUFFIXES = (".csv", ".csv.gz", ".jsonl", ".jsonl.gz")


@dataclass(frozen=True)
class S3Object:
    """One object referenced by an S3 event record."""

    bucket: str
    key: str
    size: int
    etag: str

    @property
    def is_gzip(self) -> bool:
        return self.key.endswith(".gz")

    @property
    def fmt(self) -> str:
        """File format without compression suffix: ``csv`` or ``jsonl``."""
        name = self.key[:-3] if self.is_gzip else self.key
        return name.rsplit(".", 1)[-1]

    @property
    def stem(self) -> str:
        """File name without directories and suffixes, e.g. ``store_ST001_2026-12-01``."""
        name = self.key.rsplit("/", 1)[-1]
        for suffix in sorted(SUPPORTED_SUFFIXES, key=len, reverse=True):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name


def parse_s3_event(event: dict[str, Any], prefix: str = "") -> tuple[list[S3Object], list[str]]:
    """Return (objects to process, skipped keys) from an S3 notification event.

    S3 URL-encodes object keys in notifications (spaces become ``+``), so keys are
    decoded with ``unquote_plus``. Records that are not ``ObjectCreated`` events, lie
    outside ``prefix`` or have an unsupported suffix are skipped, not failed.
    """
    objects: list[S3Object] = []
    skipped: list[str] = []
    for record in event.get("Records", []):
        if record.get("eventSource") != "aws:s3":
            continue
        s3 = record["s3"]
        key = unquote_plus(s3["object"]["key"])
        if not record.get("eventName", "").startswith("ObjectCreated"):
            skipped.append(key)
            continue
        if not key.startswith(prefix) or not key.endswith(SUPPORTED_SUFFIXES):
            skipped.append(key)
            continue
        objects.append(
            S3Object(
                bucket=s3["bucket"]["name"],
                key=key,
                size=int(s3["object"].get("size", 0)),
                etag=str(s3["object"].get("eTag", "")).strip('"'),
            )
        )
    return objects, skipped


def make_s3_event(bucket: str, key: str, size: int = 0, etag: str = "") -> dict[str, Any]:
    """Build a minimal but realistic S3 ``ObjectCreated:Put`` event (used locally and in tests)."""
    from urllib.parse import quote_plus

    return {
        "Records": [
            {
                "eventVersion": "2.1",
                "eventSource": "aws:s3",
                "awsRegion": "eu-central-1",
                "eventName": "ObjectCreated:Put",
                "s3": {
                    "bucket": {"name": bucket, "arn": f"arn:aws:s3:::{bucket}"},
                    "object": {"key": quote_plus(key, safe="/="), "size": size, "eTag": etag},
                },
            }
        ]
    }
