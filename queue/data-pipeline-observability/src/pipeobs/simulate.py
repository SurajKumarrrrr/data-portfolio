"""Deterministic synthetic run history with labelled incidents.

Real run logs with ground-truth incident labels are not publicly available, so the
project generates them: three daily pipelines with realistic weekly seasonality,
growth and noise, plus injected incidents of five kinds. Because every incident is
labelled, detection quality (recall, time-to-detect, false alerts) can be measured.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pipeobs.models import RunStatus
from pipeobs.store import MetadataStore

INCIDENT_KINDS = ("volume_drop", "volume_spike", "failure", "late", "slow")


@dataclass(frozen=True)
class PipelineProfile:
    name: str
    start_hour: int
    start_minute: int
    base_rows: float
    growth_per_day: float
    noise: float
    weekend_factor: float
    median_duration_s: float


PROFILES = (
    PipelineProfile("orders_daily", 2, 0, 48_000, 0.002, 0.04, 0.6, 420),
    PipelineProfile("web_events", 3, 0, 1_200_000, 0.001, 0.06, 1.3, 900),
    PipelineProfile("customers_snapshot", 1, 30, 210_000, 0.0003, 0.005, 1.0, 180),
)


@dataclass(frozen=True)
class Incident:
    pipeline: str
    day: int
    kind: str
    scheduled_at: datetime


@dataclass(frozen=True)
class SimulationResult:
    start: datetime
    days: int
    warmup_days: int
    incidents: list[Incident]

    @property
    def end(self) -> datetime:
        return self.start + timedelta(days=self.days)


def _pick_incident_days(rng: random.Random, low: int, high: int, n: int, min_gap: int = 3) -> list[int]:
    """Pick ``n`` days in [low, high) at least ``min_gap`` apart (uniform over valid sets)."""
    slack = (high - low) - (n - 1) * (min_gap - 1)
    if slack < n:
        raise ValueError("could not place incidents; use more days or fewer incidents")
    base = sorted(rng.sample(range(slack), n))
    return [low + b + i * (min_gap - 1) for i, b in enumerate(base)]


def simulate(
    store: MetadataStore,
    days: int = 90,
    seed: int = 42,
    start: datetime = datetime(2026, 9, 1, tzinfo=UTC),
    warmup_days: int = 35,
    incidents_per_kind: int = 2,
    profiles: tuple[PipelineProfile, ...] = PROFILES,
) -> SimulationResult:
    """Write ``days`` days of runs for each profile into ``store``."""
    rng = random.Random(seed)
    incidents: list[Incident] = []
    for prof in profiles:
        kinds = list(INCIDENT_KINDS) * incidents_per_kind
        rng.shuffle(kinds)
        inc_days = _pick_incident_days(rng, warmup_days, days - 1, len(kinds))
        by_day = dict(zip(inc_days, kinds, strict=True))

        for d in range(days):
            day = start + timedelta(days=d)
            scheduled = day.replace(hour=prof.start_hour, minute=prof.start_minute)
            started = scheduled + timedelta(minutes=rng.uniform(-5, 15))
            weekday_factor = prof.weekend_factor if day.weekday() >= 5 else 1.0
            rows = prof.base_rows * (1 + prof.growth_per_day) ** d * weekday_factor
            rows *= 1 + rng.gauss(0, prof.noise)
            duration = prof.median_duration_s * rng.lognormvariate(0, 0.15)
            kind = by_day.get(d)
            if kind:
                incidents.append(Incident(prof.name, d, kind, scheduled))

            status, error = RunStatus.SUCCESS, None
            if kind == "volume_drop":
                rows *= 0.4
            elif kind == "volume_spike":
                rows *= 2.5
            elif kind == "slow":
                duration *= 5
            elif kind == "late":
                started += timedelta(hours=rng.uniform(6, 9))
            elif kind == "failure":
                duration *= 0.3
                status, error = RunStatus.FAILED, "OperationalError: source database unreachable"

            store.record_run(
                prof.name,
                started,
                started + timedelta(seconds=duration),
                status,
                rows_written=None if status is RunStatus.FAILED else int(rows),
                error=error,
            )
    incidents.sort(key=lambda i: i.scheduled_at)
    return SimulationResult(start=start, days=days, warmup_days=warmup_days, incidents=incidents)
