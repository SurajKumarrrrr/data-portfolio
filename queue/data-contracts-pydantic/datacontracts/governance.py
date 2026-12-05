"""CI gate: published contracts are immutable and version bumps must match the change.

Two rules are enforced against the committed snapshots in ``schemas/``:

1. **Immutability** - if a snapshot exists for ``name@version``, the model's current schema
   must be identical. Changing a published contract in place is always an error.
2. **Semantic versioning** - for every pair of consecutive versions, the declared bump must
   be at least the bump required by the compatibility report (BACKWARD policy).

A version without a snapshot is reported as ``unpublished`` (run ``export`` to publish it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from datacontracts.compatibility import CompatibilityReport, compare_schemas
from datacontracts.registry import BUMP_ORDER, ContractRegistry, bump_kind, dump_schema


@dataclass
class GovernanceResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reports: list[CompatibilityReport] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_registry(registry: ContractRegistry, schema_dir: Path) -> GovernanceResult:
    result = GovernanceResult()
    for name in registry.names():
        versions = registry.versions(name)
        for version in versions:
            current = dump_schema(registry.get(name, version).json_schema())
            path = registry.snapshot_path(schema_dir, name, version)
            if not path.exists():
                result.warnings.append(f"{name}@{version}: unpublished (no snapshot)")
            elif path.read_text() != current:
                result.errors.append(
                    f"{name}@{version}: published contract was modified in place; "
                    "release a new version instead"
                )
        for old_v, new_v in zip(versions, versions[1:], strict=False):
            report = compare_schemas(
                registry.get(name, old_v).json_schema(), registry.get(name, new_v).json_schema()
            )
            result.reports.append(report)
            declared = bump_kind(old_v, new_v)
            if BUMP_ORDER[declared] < BUMP_ORDER[report.required_bump]:
                breaking = [f"{c.path} ({c.detail})" for c in report.changes if not c.backward]
                result.errors.append(
                    f"{name} {old_v} -> {new_v}: declared {declared} bump but change requires "
                    f"{report.required_bump}; breaking: {', '.join(breaking)}"
                )
    return result
