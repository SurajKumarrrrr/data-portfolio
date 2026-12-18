"""Runtime settings, read from environment variables like a real Lambda function."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Bucket names and prefixes the handler works with."""

    raw_bucket: str
    curated_bucket: str
    quarantine_bucket: str
    raw_prefix: str = "incoming/orders/"
    curated_prefix: str = "orders/"
    manifest_prefix: str = "_manifests/"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from ``ETL_*`` environment variables (with local defaults)."""
        return cls(
            raw_bucket=os.environ.get("ETL_RAW_BUCKET", "retail-raw"),
            curated_bucket=os.environ.get("ETL_CURATED_BUCKET", "retail-curated"),
            quarantine_bucket=os.environ.get("ETL_QUARANTINE_BUCKET", "retail-quarantine"),
            raw_prefix=os.environ.get("ETL_RAW_PREFIX", "incoming/orders/"),
        )
