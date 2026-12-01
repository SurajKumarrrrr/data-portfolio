"""Pipeline state (watermark + in-progress checkpoint) persisted as JSON with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Checkpoint:
    """Progress of a run that has started but not finished. Enables resume after a crash."""

    run_id: str
    since: str | None
    cursor: str | None
    max_seen: str | None
    pages_done: int = 0


@dataclass
class PipelineState:
    watermark: str | None = None
    in_progress: Checkpoint | None = None
    last_run: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineState:
        ckpt = data.get("in_progress")
        return cls(
            watermark=data.get("watermark"),
            in_progress=Checkpoint(**ckpt) if ckpt else None,
            last_run=data.get("last_run") or {},
        )


class StateStore:
    """Reads/writes :class:`PipelineState`. Writes go to a temp file + ``os.replace``,
    so a crash mid-write never leaves a truncated state file behind."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> PipelineState:
        if not self.path.exists():
            return PipelineState()
        return PipelineState.from_dict(json.loads(self.path.read_text(encoding="utf-8")))

    def save(self, state: PipelineState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".state-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state.to_dict(), fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
