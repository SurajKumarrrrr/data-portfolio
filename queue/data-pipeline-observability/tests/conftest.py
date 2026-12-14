from datetime import UTC, datetime, timedelta

import pytest

from pipeobs.config import PipelineConfig, ScheduleConfig
from pipeobs.models import RunStatus
from pipeobs.store import MetadataStore

T0 = datetime(2026, 9, 1, tzinfo=UTC)  # a Tuesday


@pytest.fixture
def store():
    s = MetadataStore()
    yield s
    s.close()


@pytest.fixture
def cfg() -> PipelineConfig:
    return PipelineConfig(name="orders", schedule=ScheduleConfig(hour=2, minute=0, grace_minutes=45))


def add_daily_runs(store, days, rows=1000, duration_min=10, pipeline="orders", start=T0, hour=2):
    """Insert one successful run per day starting at ``hour``:00 UTC."""
    for d in range(days):
        started = start + timedelta(days=d, hours=hour)
        store.record_run(
            pipeline, started, started + timedelta(minutes=duration_min), RunStatus.SUCCESS, rows_written=rows + d % 3
        )
