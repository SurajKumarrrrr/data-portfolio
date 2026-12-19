"""Structural integrity checks for the raw vault. Each check counts violating rows."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

from datavault.model import HUBS, LINKS, SATELLITES, Hub, Link


@dataclass(frozen=True)
class CheckResult:
    name: str
    violations: int

    @property
    def passed(self) -> bool:
        return self.violations == 0


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    value = con.execute(sql).fetchall()[0][0]
    return int(value) if value is not None else 0


def build_checks() -> dict[str, str]:
    """Return ``{check_name: SQL returning a violation count}`` derived from the model."""
    checks: dict[str, str] = {}
    for hub in HUBS:
        checks[f"{hub.name}: duplicate business keys"] = (
            f"SELECT count(*) - count(DISTINCT {hub.business_key}) FROM {hub.name}"
        )
        checks[f"{hub.name}: malformed hash keys"] = (
            f"SELECT count(*) FROM {hub.name} WHERE length({hub.hash_key}) <> 32"
        )
    for link in LINKS:
        for hub in link.hubs:
            checks[f"{link.name}: orphan {hub.hash_key}"] = (
                f"SELECT count(*) FROM {link.name} l WHERE NOT EXISTS "
                f"(SELECT 1 FROM {hub.name} h WHERE h.{hub.hash_key} = l.{hub.hash_key})"
            )
    for sat in SATELLITES:
        parent: Hub | Link = sat.parent
        pk = sat.parent_hash_key
        checks[f"{sat.name}: orphan parent"] = (
            f"SELECT count(*) FROM {sat.name} s WHERE NOT EXISTS "
            f"(SELECT 1 FROM {parent.name} p WHERE p.{pk} = s.{pk})"
        )
        checks[f"{sat.name}: unchanged consecutive versions"] = (
            "SELECT count(*) FROM ("
            f"SELECT hashdiff, lag(hashdiff) OVER (PARTITION BY {pk} ORDER BY load_dts) AS prev "
            f"FROM {sat.name}) WHERE hashdiff = prev"
        )
    return checks


def run_checks(con: duckdb.DuckDBPyConnection) -> list[CheckResult]:
    return [CheckResult(name, _scalar(con, sql)) for name, sql in build_checks().items()]
