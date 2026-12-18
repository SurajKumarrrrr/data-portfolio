from __future__ import annotations

import os

import boto3
import pytest
from moto import mock_aws

from s3etl.config import Settings

REGION = "eu-central-1"


@pytest.fixture(autouse=True)
def aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake credentials so nothing can ever reach a real AWS account."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    for var in ("ETL_RAW_BUCKET", "ETL_CURATED_BUCKET", "ETL_QUARANTINE_BUCKET", "ETL_RAW_PREFIX"):
        os.environ.pop(var, None)


@pytest.fixture
def settings() -> Settings:
    return Settings.from_env()


@pytest.fixture
def s3(settings: Settings):
    with mock_aws():
        client = boto3.client("s3", region_name=REGION)
        for b in (settings.raw_bucket, settings.curated_bucket, settings.quarantine_bucket):
            client.create_bucket(Bucket=b, CreateBucketConfiguration={"LocationConstraint": REGION})
        yield client
