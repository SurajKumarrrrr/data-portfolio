"""Compare the loaded table with the source of truth."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReconcileReport:
    source_rows: int
    target_rows: int
    missing: int  # in source, not in target
    stale: int  # in both, but target holds an older version
    extra: int  # in target, not in source

    @property
    def ok(self) -> bool:
        return self.missing == 0 and self.stale == 0 and self.extra == 0


def reconcile(source: dict[int, tuple], target: dict[int, tuple]) -> ReconcileReport:
    missing = sum(1 for k in source if k not in target)
    extra = sum(1 for k in target if k not in source)
    stale = sum(1 for k, v in source.items() if k in target and target[k] != v)
    return ReconcileReport(len(source), len(target), missing, stale, extra)
