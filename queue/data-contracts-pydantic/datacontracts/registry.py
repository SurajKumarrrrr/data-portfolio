"""A small in-process contract registry: (contract name, semantic version) -> Pydantic model."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")

BUMP_ORDER = {"patch": 0, "minor": 1, "major": 2}


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse 'MAJOR.MINOR.PATCH' into a tuple of ints."""
    match = _SEMVER.match(version)
    if not match:
        raise ValueError(f"not a semantic version: {version!r}")
    major, minor, patch = (int(g) for g in match.groups())
    return major, minor, patch


def bump_kind(old: str, new: str) -> str:
    """Return which part of the version was bumped going from ``old`` to ``new``."""
    o, n = parse_semver(old), parse_semver(new)
    if n <= o:
        raise ValueError(f"version must increase: {old} -> {new}")
    if n[0] > o[0]:
        return "major"
    if n[1] > o[1]:
        return "minor"
    return "patch"


@dataclass(frozen=True)
class ContractVersion:
    """One published version of a contract."""

    name: str
    version: str
    model: type[BaseModel]

    def json_schema(self) -> dict[str, Any]:
        """JSON Schema of the contract (the language-neutral artefact we snapshot)."""
        schema = self.model.model_json_schema(mode="validation")
        schema["x-contract"] = {"name": self.name, "version": self.version}
        return schema


class ContractRegistry:
    """Keeps every version of every contract, ordered by semantic version."""

    def __init__(self) -> None:
        self._contracts: dict[str, dict[str, ContractVersion]] = {}

    def register(self, name: str, version: str) -> Callable[[type[BaseModel]], type[BaseModel]]:
        """Class decorator that registers a Pydantic model as ``name@version``."""
        parse_semver(version)

        def decorator(model: type[BaseModel]) -> type[BaseModel]:
            versions = self._contracts.setdefault(name, {})
            if version in versions:
                raise ValueError(f"{name}@{version} is already registered")
            versions[version] = ContractVersion(name, version, model)
            return model

        return decorator

    def names(self) -> list[str]:
        return sorted(self._contracts)

    def versions(self, name: str) -> list[str]:
        if name not in self._contracts:
            raise KeyError(f"unknown contract: {name}")
        return sorted(self._contracts[name], key=parse_semver)

    def get(self, name: str, version: str) -> ContractVersion:
        try:
            return self._contracts[name][version]
        except KeyError as exc:
            raise KeyError(f"unknown contract version: {name}@{version}") from exc

    def latest(self, name: str) -> ContractVersion:
        return self.get(name, self.versions(name)[-1])

    # --- snapshots -------------------------------------------------------------------------

    @staticmethod
    def snapshot_path(schema_dir: Path, name: str, version: str) -> Path:
        return schema_dir / name / f"{version}.json"

    def export_snapshots(self, schema_dir: Path, overwrite: bool = False) -> list[Path]:
        """Write JSON Schema snapshots for versions that have none yet.

        Published snapshots are treated as immutable; ``overwrite`` exists only for local
        experiments and is never used by CI.
        """
        written: list[Path] = []
        for name in self.names():
            for version in self.versions(name):
                path = self.snapshot_path(schema_dir, name, version)
                if path.exists() and not overwrite:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(dump_schema(self.get(name, version).json_schema()))
                written.append(path)
        return written


def dump_schema(schema: dict[str, Any]) -> str:
    """Deterministic serialisation so snapshots diff cleanly in Git."""
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"
