"""Cross-check the statically inferred schemas against a real engine (DuckDB).

Every source table is created empty with its declared types, every model is created as a view
in dependency order, and DuckDB's own column names and types are compared with what sqlglot
inferred. This catches lineage that looks plausible but describes a query the engine would
reject or shape differently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
from sqlglot import exp

from collineage.lineage import LineageResult
from collineage.project import DIALECT


@dataclass
class VerifyReport:
    models_checked: int = 0
    names_match: int = 0
    columns_checked: int = 0
    types_match: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.models_checked > 0 and self.names_match == self.models_checked


def _type_family(dtype: str) -> exp.DataType.Type | None:
    try:
        return exp.DataType.build(dtype, dialect=DIALECT).this
    except Exception:  # noqa: BLE001 - unknown/unsupported type names
        return None


def verify_with_duckdb(result: LineageResult) -> VerifyReport:
    report = VerifyReport()
    con = duckdb.connect(":memory:")
    try:
        for table, cols in result.project.sources.items():
            schema, name = table.split(".", 1)
            con.execute(f'create schema if not exists "{schema}"')
            ddl = ", ".join(f'"{c}" {t}' for c, t in cols.items())
            con.execute(f'create table "{schema}"."{name}" ({ddl})')
        for name in result.project.topological_order():
            if name not in result.columns:
                continue
            model = result.project.models[name]
            con.execute(f'create view main."{name}" as {model.sql}')
            actual = con.execute(f'describe main."{name}"').fetchall()
            actual_cols = [(row[0], row[1]) for row in actual]
            inferred = result.columns[name]
            report.models_checked += 1
            if [c for c, _ in actual_cols] == list(inferred):
                report.names_match += 1
            else:
                report.mismatches.append(
                    f"{name}: duckdb {[c for c, _ in actual_cols]} vs inferred {list(inferred)}"
                )
                continue
            for col, duck_type in actual_cols:
                report.columns_checked += 1
                ours = _type_family(inferred[col])
                if ours is not None and ours == _type_family(duck_type):
                    report.types_match += 1
                else:
                    report.mismatches.append(
                        f"{name}.{col}: duckdb {duck_type} vs inferred {inferred[col]}"
                    )
    finally:
        con.close()
    return report
