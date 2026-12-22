"""Run ``EXPLAIN (ANALYZE, FORMAT JSON)`` and turn the operator tree into metrics.

The parser is tolerant of the key names used by older DuckDB releases
(``operator_cardinality`` / ``operator_type``) and the 2.x ones
(``intermediate_rows`` / ``type``), so the same code reads both.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import duckdb

JOIN_TYPES = {"HASH_JOIN", "NESTED_LOOP_JOIN", "PIECEWISE_MERGE_JOIN", "CROSS_PRODUCT"}
_FILES_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


@dataclass
class Operator:
    name: str
    type: str
    rows: int
    timing_s: float
    extra: dict
    raw: dict = field(repr=False)


@dataclass
class QueryProfile:
    """Aggregated metrics of one profiled query."""

    operators: list[Operator]
    bytes_read: int | None

    @property
    def scans(self) -> list[Operator]:
        return [op for op in self.operators if op.type == "TABLE_SCAN"]

    @property
    def rows_scanned(self) -> int:
        """Rows emitted by all table scans (after pushed-down filters)."""
        return sum(int(op.raw.get("rows_scanned", op.rows)) for op in self.scans)

    @property
    def row_groups_scanned(self) -> int | None:
        vals = [op.raw.get("row_groups_scanned") for op in self.scans]
        return None if any(v is None for v in vals) else sum(vals)

    @property
    def row_groups_total(self) -> int | None:
        vals = [op.raw.get("total_row_groups_to_scan") for op in self.scans]
        return None if any(v is None for v in vals) else sum(vals)

    @property
    def files_scanned(self) -> tuple[int, int] | None:
        """(files read, files in the glob) summed over scans, if DuckDB reports it."""
        read = total = 0
        found = False
        for op in self.scans:
            m = _FILES_RE.search(str(op.extra.get("Scanning Files", "")))
            if m:
                read, total, found = read + int(m[1]), total + int(m[2]), True
            elif "Total Files Read" in op.extra:
                n = int(op.extra["Total Files Read"])
                read, total, found = read + n, total + n, True
        return (read, total) if found else None

    @property
    def join_rows(self) -> int:
        """Sum of rows produced by join operators: a proxy for intermediate work."""
        return sum(op.rows for op in self.operators if op.type in JOIN_TYPES)

    @property
    def total_rows(self) -> int:
        """Sum of rows produced by every operator."""
        return sum(op.rows for op in self.operators)

    def join_sequence(self) -> list[str]:
        """Join operators top-down with their output cardinality, e.g. ``HASH_JOIN:1203``."""
        return [f"{op.type}:{op.rows}" for op in self.operators if op.type in JOIN_TYPES]


def _walk(node: dict) -> Iterator[dict]:
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def parse_profile(doc: dict | str) -> QueryProfile:
    """Parse the JSON document produced by ``EXPLAIN (ANALYZE, FORMAT JSON)``."""
    if isinstance(doc, str):
        doc = json.loads(doc)
    roots = doc.get("operator") or doc.get("children") or []
    if isinstance(roots, dict):
        roots = [roots]
    operators: list[Operator] = []
    for root in roots:
        for node in _walk(root):
            op_type = node.get("type") or node.get("operator_type") or ""
            if op_type in {"RESULT_COLLECTOR", "EXPLAIN_ANALYZE", "QUERY"}:
                continue
            extra = node.get("extra_info") or {}
            operators.append(
                Operator(
                    name=node.get("name") or node.get("operator_name") or op_type,
                    type=op_type,
                    rows=int(node.get("intermediate_rows", node.get("operator_cardinality", 0))),
                    timing_s=float(node.get("timing", node.get("operator_timing", 0.0))),
                    extra=extra if isinstance(extra, dict) else {},
                    raw=node,
                )
            )
    io = doc.get("io") or {}
    bytes_read = io.get("total_bytes_read")
    return QueryProfile(operators=operators, bytes_read=bytes_read)


def profile_query(con: duckdb.DuckDBPyConnection, sql: str) -> QueryProfile:
    """Execute ``sql`` once under EXPLAIN ANALYZE and return the parsed profile."""
    row = con.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}").fetchone()
    return parse_profile(row[-1])


def plan_operator_names(con: duckdb.DuckDBPyConnection, sql: str) -> list[str]:
    """Operator names of the physical plan *without* executing it (plain EXPLAIN)."""
    row = con.execute(f"EXPLAIN (FORMAT JSON) {sql}").fetchone()
    doc = json.loads(row[-1])
    roots = doc if isinstance(doc, list) else [doc]
    return [n.get("name", "") for root in roots for n in _walk(root)]
