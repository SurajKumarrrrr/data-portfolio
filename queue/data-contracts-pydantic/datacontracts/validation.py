"""Validate a batch of records against a contract and route failures to a dead-letter queue."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class DeadLetter:
    """A rejected record plus machine-readable reasons."""

    index: int
    record: Any
    errors: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "record": self.record, "errors": self.errors}


@dataclass
class ValidationReport:
    contract: str
    total: int = 0
    valid: list[BaseModel] = field(default_factory=list)
    valid_indices: list[int] = field(default_factory=list)
    dead_letters: list[DeadLetter] = field(default_factory=list)

    @property
    def invalid(self) -> int:
        return len(self.dead_letters)

    @property
    def pass_rate(self) -> float:
        return len(self.valid) / self.total if self.total else 1.0

    def errors_by_field(self) -> Counter[str]:
        return Counter(e["loc"] for d in self.dead_letters for e in d.errors)

    def errors_by_type(self) -> Counter[str]:
        return Counter(e["type"] for d in self.dead_letters for e in d.errors)

    def summary(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "total": self.total,
            "valid": len(self.valid),
            "invalid": self.invalid,
            "pass_rate": round(self.pass_rate, 4),
            "errors_by_type": dict(self.errors_by_type().most_common()),
            "errors_by_field": dict(self.errors_by_field().most_common()),
        }


def _format_errors(exc: ValidationError) -> list[dict[str, str]]:
    return [
        {
            "loc": ".".join(str(p) for p in err["loc"]) or "$",
            "type": err["type"],
            "msg": err["msg"],
        }
        for err in exc.errors(include_url=False, include_input=False)
    ]


def validate_batch(
    records: Iterable[Any],
    model: type[BaseModel],
    contract: str = "",
    unique_key: str | None = None,
) -> ValidationReport:
    """Validate records one by one; optionally enforce a batch-level unique key.

    Record-level rules come from the contract. Uniqueness can only be checked across
    records, so it is a separate, explicit batch rule: the first valid occurrence wins and
    later duplicates are dead-lettered with type ``duplicate_key``.
    """
    report = ValidationReport(contract=contract or model.__name__)
    seen: set[Any] = set()
    for index, record in enumerate(records):
        report.total += 1
        try:
            obj = model.model_validate(record)
        except ValidationError as exc:
            report.dead_letters.append(DeadLetter(index, record, _format_errors(exc)))
            continue
        if unique_key is not None:
            key = getattr(obj, unique_key)
            if key in seen:
                error = {"loc": unique_key, "type": "duplicate_key", "msg": f"duplicate {key}"}
                report.dead_letters.append(DeadLetter(index, record, [error]))
                continue
            seen.add(key)
        report.valid.append(obj)
        report.valid_indices.append(index)
    return report
