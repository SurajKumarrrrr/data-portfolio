"""Graph queries on top of extracted lineage: trace, impact analysis, unused columns."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import networkx as nx

from collineage.lineage import LineageResult

PUBLIC_LAYERS = {"marts", "exposures"}


@dataclass
class Impact:
    """What breaks or changes if ``column`` changes."""

    column: str
    downstream: dict[str, list[str]] = field(default_factory=dict)  # model -> columns
    filter_models: list[str] = field(default_factory=list)  # read it in JOIN/WHERE/GROUP BY
    exposed: list[str] = field(default_factory=list)  # impacted columns of public models

    @property
    def n_columns(self) -> int:
        return sum(len(v) for v in self.downstream.values())

    @property
    def models(self) -> list[str]:
        return sorted(set(self.downstream) | set(self.filter_models))


class LineageGraph:
    """Column graph (nodes ``table.column``) plus table graph (nodes table ids)."""

    def __init__(self, result: LineageResult) -> None:
        self.result = result
        self.columns = nx.DiGraph()
        self.tables = nx.DiGraph()
        for table, cols in result.columns.items():
            is_source = table in result.project.sources
            self.tables.add_node(table, source=is_source)
            for col, dtype in cols.items():
                self.columns.add_node(f"{table}.{col}", table=table, column=col, type=dtype)
        for edge in result.edges:
            self.columns.add_edge(edge.src, edge.dst, kind=edge.kind)
        for name, model in result.project.models.items():
            for ref in model.refs:
                self.tables.add_edge(ref, name)

    # ------------------------------------------------------------------ helpers
    def _split(self, node: str) -> tuple[str, str]:
        data = self.columns.nodes[node]
        return data["table"], data["column"]

    def _require(self, column: str) -> None:
        if column not in self.columns:
            raise KeyError(f"unknown column {column!r} (expected 'table.column')")

    def public_models(self) -> set[str]:
        """The public interface: models in a ``marts`` folder or that nothing else reads."""
        models = self.result.project.models
        return {
            m for m in models
            if models[m].layer in PUBLIC_LAYERS or self.tables.out_degree(m) == 0
        }

    # ------------------------------------------------------------------ queries
    def upstream(self, column: str) -> list[str]:
        """Every column ``column`` is (transitively) computed from."""
        self._require(column)
        return sorted(nx.ancestors(self.columns, column))

    def root_sources(self, column: str) -> list[str]:
        """Raw source columns at the very start of ``column``'s lineage."""
        sources = self.result.project.sources
        return [c for c in self.upstream(column) if self._split(c)[0] in sources]

    def trace_edges(self, column: str) -> list[tuple[str, str, str]]:
        """Edges of the upstream sub-graph of ``column``, for rendering."""
        nodes = set(self.upstream(column)) | {column}
        sub = self.columns.subgraph(nodes)
        return sorted((u, v, d["kind"]) for u, v, d in sub.edges(data=True))

    def impact(self, column: str) -> Impact:
        """Columns and models affected by a change to ``column``."""
        self._require(column)
        report = Impact(column=column)
        affected = nx.descendants(self.columns, column)
        grouped: dict[str, list[str]] = {}
        for node in sorted(affected):
            table, col = self._split(node)
            grouped.setdefault(table, []).append(col)
        report.downstream = grouped

        touched = {self._split(n) for n in affected | {column}}
        report.filter_models = sorted(
            model
            for model in self.result.references
            if self.result.filter_references(model) & touched
        )
        leaves = self.public_models()
        report.exposed = sorted(n for n in affected if self._split(n)[0] in leaves)
        return report

    # ------------------------------------------------------------------ hygiene
    def unused_source_columns(self) -> list[str]:
        """Raw columns no model reads at all: candidates to stop ingesting."""
        read = {f"{t}.{c}" for refs in self.result.references.values() for t, c in refs}
        out = []
        for table, cols in self.result.project.sources.items():
            out.extend(f"{table}.{c}" for c in cols if f"{table}.{c}" not in read)
        return sorted(out)

    def dead_end_columns(self) -> list[str]:
        """Columns of internal (non-public) models that no downstream model reads."""
        read = {f"{t}.{c}" for refs in self.result.references.values() for t, c in refs}
        leaves = self.public_models()
        out = []
        for model in self.result.project.models:
            if model in leaves or model not in self.result.columns:
                continue
            out.extend(
                f"{model}.{c}" for c in self.result.columns[model] if f"{model}.{c}" not in read
            )
        return sorted(out)

    def stats(self) -> dict[str, object]:
        res = self.result
        model_cols = sum(len(res.columns[m]) for m in res.project.models if m in res.columns)
        no_lineage = [
            n for n in self.columns
            if self._split(n)[0] in res.project.models and self.columns.in_degree(n) == 0
        ]
        longest = nx.dag_longest_path(self.columns) if self.columns.number_of_edges() else []
        return {
            "models": len(res.project.models),
            "sources": len(res.project.sources),
            "source_columns": sum(len(c) for c in res.project.sources.values()),
            "model_columns": model_cols,
            "edges": len(res.edges),
            "edges_by_kind": dict(sorted(Counter(e.kind for e in res.edges).items())),
            "columns_without_upstream": sorted(no_lineage),
            "longest_path": longest,
            "seconds": round(res.seconds, 3),
        }
