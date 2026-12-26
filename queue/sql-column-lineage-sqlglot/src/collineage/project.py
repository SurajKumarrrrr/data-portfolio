"""Load a project: SQL model files plus a YAML file declaring raw source tables.

Conventions (deliberately close to dbt, without Jinja):

* every ``*.sql`` file under ``models/`` is one model, named after the file stem;
* models reference each other by bare name (``from stg_orders``);
* raw tables are referenced as ``<schema>.<table>`` and declared in ``sources.yml``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp
from sqlglot.errors import ParseError

DIALECT = "duckdb"
MODEL_DB = "main"


class ProjectError(Exception):
    """Raised when the project layout itself is invalid (duplicate models, cycles...)."""


@dataclass
class Model:
    """One SQL model file."""

    name: str
    path: Path
    sql: str
    layer: str
    ast: exp.Expression | None = None
    parse_error: str | None = None
    refs: set[str] = field(default_factory=set)  # table ids: "stg_orders" or "raw.orders"


@dataclass
class Project:
    """All models and sources of a SQL project."""

    root: Path
    sources: dict[str, dict[str, str]]  # "raw.orders" -> {column: type}
    models: dict[str, Model]

    def model_deps(self, name: str) -> set[str]:
        """Upstream *models* (not sources) of a model."""
        return {r for r in self.models[name].refs if r in self.models}

    def unknown_refs(self, name: str) -> set[str]:
        """Referenced tables that are neither a model nor a declared source."""
        return {r for r in self.models[name].refs if r not in self.models and r not in self.sources}

    def topological_order(self) -> list[str]:
        """Models sorted so every model comes after its upstream models.

        Ties are broken alphabetically, so the order is deterministic.
        """
        remaining = {name: set(self.model_deps(name)) for name in self.models}
        order: list[str] = []
        while remaining:
            ready = sorted(n for n, deps in remaining.items() if not deps)
            if not ready:
                raise ProjectError(f"dependency cycle between models: {sorted(remaining)}")
            for n in ready:
                order.append(n)
                del remaining[n]
            for deps in remaining.values():
                deps.difference_update(ready)
        return order


def table_id(table: exp.Table) -> str:
    """Stable id of a physical table: bare model name, or ``schema.table`` for sources."""
    db = table.db
    if not db or db == MODEL_DB:
        return table.name
    return f"{db}.{table.name}"


def referenced_tables(ast: exp.Expression) -> set[str]:
    """Physical tables a query reads from, ignoring CTE names."""
    cte_names = {cte.alias_or_name for cte in ast.find_all(exp.CTE)}
    refs = set()
    for table in ast.find_all(exp.Table):
        if not table.db and table.name in cte_names:
            continue
        refs.add(table_id(table))
    return refs


def parse_model(name: str, path: Path, layer: str, sql: str) -> Model:
    model = Model(name=name, path=path, sql=sql, layer=layer)
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except ParseError as err:
        model.parse_error = str(err).splitlines()[0]
        return model
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        model.parse_error = "a model must contain exactly one SELECT statement"
        return model
    model.ast = statements[0]
    model.refs = referenced_tables(model.ast)
    return model


def load_sources(path: Path) -> dict[str, dict[str, str]]:
    raw = yaml.safe_load(path.read_text()) or {}
    sources: dict[str, dict[str, str]] = {}
    for schema, tables in (raw.get("sources") or {}).items():
        for table, columns in (tables or {}).items():
            sources[f"{schema}.{table}"] = {str(c): str(t) for c, t in (columns or {}).items()}
    return sources


def load_project(root: str | Path) -> Project:
    """Read ``<root>/sources.yml`` and every ``<root>/models/**/*.sql``."""
    root = Path(root)
    sources_file = root / "sources.yml"
    sources = load_sources(sources_file) if sources_file.exists() else {}
    models: dict[str, Model] = {}
    for path in sorted((root / "models").rglob("*.sql")):
        name = path.stem
        if name in models:
            raise ProjectError(f"duplicate model name {name!r}: {models[name].path} and {path}")
        if f"{MODEL_DB}.{name}" in sources or name in sources:
            raise ProjectError(f"model {name!r} clashes with a source table")
        layer = path.parent.name if path.parent != root / "models" else "models"
        models[name] = parse_model(name, path, layer, path.read_text())
    return Project(root=root, sources=sources, models=models)


def apply_overlay(base: Path, overlay: Path, target: Path) -> Path:
    """Copy ``base`` to ``target`` and overwrite it with the files in ``overlay``.

    This simulates a pull request: ``overlay`` contains only the changed files.
    """
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(base, target)
    for src in overlay.rglob("*"):
        if src.is_file():
            dest = target / src.relative_to(overlay)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    return target
