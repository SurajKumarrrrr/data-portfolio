"""Column-level lineage extraction.

Each model is resolved against the schema of everything upstream of it (sources plus models
already processed in topological order). sqlglot's ``qualify`` expands ``SELECT *`` and binds
every column to a table, and ``sqlglot.lineage`` walks each output column back through CTEs and
subqueries to the physical columns it is computed from. The result is one edge per
(upstream column -> output column) pair, labelled with how the value was transformed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from sqlglot import exp
from sqlglot.errors import OptimizeError, SqlglotError
from sqlglot.lineage import Node, lineage
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from collineage.project import DIALECT, MODEL_DB, Project, table_id

# Ordered from weakest to strongest transformation; when several paths link the same pair of
# columns the strongest label wins.
KINDS = ("direct", "rename", "transform", "aggregate")


@dataclass(frozen=True, order=True)
class ColumnEdge:
    """``src_table.src_column`` feeds ``dst_table.dst_column``."""

    src_table: str
    src_column: str
    dst_table: str
    dst_column: str
    kind: str

    @property
    def src(self) -> str:
        return f"{self.src_table}.{self.src_column}"

    @property
    def dst(self) -> str:
        return f"{self.dst_table}.{self.dst_column}"


@dataclass
class LineageResult:
    """Everything extracted from a project."""

    project: Project
    columns: dict[str, dict[str, str]]  # table id -> {column: type}, sources and models
    edges: list[ColumnEdge] = field(default_factory=list)
    # physical columns a model reads anywhere (SELECT, JOIN, WHERE, GROUP BY, ...)
    references: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.errors and not self.skipped

    def output_columns(self, table: str) -> list[str]:
        return list(self.columns.get(table, {}))

    def filter_references(self, model: str) -> set[tuple[str, str]]:
        """Columns a model reads that do not flow into any of its outputs (joins, filters)."""
        flowing = {(e.src_table, e.src_column) for e in self.edges if e.dst_table == model}
        return self.references.get(model, set()) - flowing


def _schema_for(columns: dict[str, dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    """Nest ``{"raw.orders": cols, "stg_orders": cols}`` into sqlglot's ``{db: {table: cols}}``."""
    nested: dict[str, dict[str, dict[str, str]]] = {}
    for tid, cols in columns.items():
        db, _, name = tid.rpartition(".")
        nested.setdefault(db or MODEL_DB, {})[name] = cols
    return nested


def _step_kind(node: Node) -> str:
    """Classify the expression of a single lineage node."""
    expr = node.expression
    if isinstance(expr, exp.Table):
        return "direct"
    inner = expr.this if isinstance(expr, exp.Alias) else expr
    if inner.find(exp.AggFunc) is not None:
        return "aggregate"
    if isinstance(inner, exp.Column):
        return "direct" if inner.name == expr.alias_or_name else "rename"
    return "transform"


def _leaf_paths(root: Node) -> list[tuple[list[Node], Node]]:
    """All (intermediate nodes, leaf) paths of a lineage tree."""
    paths: list[tuple[list[Node], Node]] = []
    stack: list[tuple[Node, list[Node]]] = [(root, [])]
    while stack:
        node, trail = stack.pop()
        if not node.downstream:
            paths.append((trail, node))
            continue
        for child in node.downstream:
            stack.append((child, [*trail, node]))
    return paths


def _path_kind(trail: list[Node]) -> str:
    kinds = [_step_kind(n) for n in trail]
    strongest = max(kinds, key=KINDS.index) if kinds else "direct"
    if strongest == "direct" and any(k == "rename" for k in kinds):
        return "rename"
    return strongest


def column_edges(
    model: str, query: exp.Expression, schema: dict, outputs: list[str]
) -> list[ColumnEdge]:
    """Edges from upstream physical columns into each output column of ``model``."""
    best: dict[tuple[str, str, str], str] = {}
    for out in outputs:
        root = lineage(out, query, schema=schema, dialect=DIALECT)
        for trail, leaf in _leaf_paths(root):
            if not isinstance(leaf.source, exp.Table):
                continue  # constants or COUNT(*): no upstream column
            src_table = table_id(leaf.source)
            src_column = leaf.name.rsplit(".", 1)[-1].strip('"')
            key = (src_table, src_column, out)
            kind = _path_kind(trail)
            # a column renamed on the way still counts as renamed at the model boundary
            if kind == "direct" and src_column != out:
                kind = "rename"
            if key not in best or KINDS.index(kind) > KINDS.index(best[key]):
                best[key] = kind
    return sorted(ColumnEdge(s, c, model, o, k) for (s, c, o), k in best.items())


def physical_references(query: exp.Expression) -> set[tuple[str, str]]:
    """Every (table, column) a qualified query reads, wherever it is used."""
    refs: set[tuple[str, str]] = set()
    for scope in traverse_scope(query):
        for column in scope.columns:
            source = scope.sources.get(column.table)
            if isinstance(source, exp.Table):
                refs.add((table_id(source), column.name))
    return refs


def build_lineage(project: Project) -> LineageResult:
    """Resolve every model and extract its column-level lineage."""
    start = time.perf_counter()
    result = LineageResult(project=project, columns=dict(project.sources))
    for name in project.topological_order():
        model = project.models[name]
        failed_upstream = sorted(
            d for d in project.model_deps(name) if d in result.errors or d in result.skipped
        )
        if model.parse_error:
            result.errors[name] = f"parse error: {model.parse_error}"
            continue
        if unknown := project.unknown_refs(name):
            result.errors[name] = f"unknown table(s): {', '.join(sorted(unknown))}"
            continue
        if failed_upstream:
            result.skipped[name] = f"upstream failed: {', '.join(failed_upstream)}"
            continue

        schema = _schema_for(result.columns)
        try:
            query = qualify(
                model.ast.copy(), schema=schema, dialect=DIALECT, db=MODEL_DB,
                validate_qualify_columns=True,
            )
            typed = annotate_types(query.copy(), schema=schema, dialect=DIALECT)
        except (OptimizeError, SqlglotError) as err:
            result.errors[name] = f"cannot resolve: {str(err).splitlines()[0]}"
            continue

        outputs: dict[str, str] = {}
        for select in typed.selects:
            col = select.alias_or_name
            if col in outputs:
                result.errors[name] = f"duplicate output column {col!r}"
                break
            if col.startswith("_col_"):
                result.warnings.append(f"{name}: unnamed expression exposed as {col!r}")
            dtype = select.type.sql(dialect=DIALECT) if select.type else "UNKNOWN"
            outputs[col] = dtype
        if name in result.errors:
            continue

        result.columns[name] = outputs
        result.edges.extend(column_edges(name, query, schema, list(outputs)))
        result.references[name] = physical_references(query)
    result.seconds = time.perf_counter() - start
    return result
