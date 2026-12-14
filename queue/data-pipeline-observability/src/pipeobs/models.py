"""Core data types shared by the store, checks and alerting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class Severity(StrEnum):
    """Outcome of a single check. SKIP means 'not enough information to judge'."""

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"

    @property
    def is_alert(self) -> bool:
        return self in (Severity.WARN, Severity.FAIL)


@dataclass(frozen=True)
class Run:
    run_id: str
    pipeline: str
    started_at: datetime
    finished_at: datetime | None
    status: RunStatus
    rows_written: int | None = None
    error: str | None = None

    @property
    def duration_s(self) -> float | None:
        if self.finished_at is None:
            return None
        return (self.finished_at - self.started_at).total_seconds()


@dataclass(frozen=True)
class CheckResult:
    pipeline: str
    check: str
    status: Severity
    message: str
    evaluated_at: datetime
    observed: float | None = None
    expected: str | None = None

    @property
    def key(self) -> str:
        return f"{self.pipeline}:{self.check}"
