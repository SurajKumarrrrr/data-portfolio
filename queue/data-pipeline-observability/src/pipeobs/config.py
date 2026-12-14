"""Per-pipeline monitoring configuration, loaded from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

VolumeMethod = Literal["robust_z", "static_pct"]


@dataclass(frozen=True)
class ScheduleConfig:
    """Daily schedule (UTC). A run must have *started* within ``grace_minutes``."""

    hour: int
    minute: int = 0
    grace_minutes: int = 45
    early_tolerance_minutes: int = 30


@dataclass(frozen=True)
class FreshnessConfig:
    warn_after_hours: float = 12.0
    fail_after_hours: float = 28.0


@dataclass(frozen=True)
class VolumeConfig:
    method: VolumeMethod = "robust_z"
    same_weekday: bool = True
    lookback_runs: int = 56  # successful runs to consider before weekday filtering
    min_history: int = 4
    z_warn: float = 3.5
    z_fail: float = 6.0
    min_rel_change: float = 0.15  # robust_z also needs |value/median - 1| >= this
    pct_threshold: float = 0.3  # used by static_pct
    max_age_hours: float = 24.0  # only judge loads that are this recent


@dataclass(frozen=True)
class DurationConfig:
    lookback_runs: int = 14
    min_history: int = 5
    warn_factor: float = 2.0
    fail_factor: float = 3.0
    max_age_hours: float = 24.0


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    schedule: ScheduleConfig | None = None
    freshness: FreshnessConfig = field(default_factory=FreshnessConfig)
    volume: VolumeConfig = field(default_factory=VolumeConfig)
    duration: DurationConfig = field(default_factory=DurationConfig)


def _build(name: str, raw: dict[str, Any]) -> PipelineConfig:
    return PipelineConfig(
        name=name,
        schedule=ScheduleConfig(**raw["schedule"]) if "schedule" in raw else None,
        freshness=FreshnessConfig(**raw.get("freshness", {})),
        volume=VolumeConfig(**raw.get("volume", {})),
        duration=DurationConfig(**raw.get("duration", {})),
    )


def load_config(path: str | Path) -> list[PipelineConfig]:
    """Load ``[pipelines.<name>]`` tables from a TOML file."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    pipelines = data.get("pipelines", {})
    if not pipelines:
        raise ValueError(f"no [pipelines.*] tables found in {path}")
    return [_build(name, raw) for name, raw in pipelines.items()]
