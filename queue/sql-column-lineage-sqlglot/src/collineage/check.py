"""CI check: compare lineage of a base branch with a pull request and flag breaking changes."""

from __future__ import annotations

from dataclasses import dataclass, field

from collineage.graph import LineageGraph
from collineage.lineage import LineageResult

SEVERITIES = ("error", "warning", "info")


@dataclass(frozen=True)
class Finding:
    severity: str
    model: str
    message: str
    impacted: tuple[str, ...] = ()


@dataclass
class CheckReport:
    findings: list[Finding] = field(default_factory=list)

    def by_severity(self, severity: str) -> list[Finding]:
        return [f for f in self.findings if f.severity == severity]

    def failed(self, strict: bool = False) -> bool:
        if self.by_severity("error"):
            return True
        return strict and bool(self.by_severity("warning"))

    def counts(self) -> dict[str, int]:
        return {s: len(self.by_severity(s)) for s in SEVERITIES}


def _removed_columns(base: LineageResult, head: LineageResult) -> dict[str, list[str]]:
    removed: dict[str, list[str]] = {}
    for model in base.project.models:
        if model not in base.columns:
            continue
        if model in head.project.models and model not in head.columns:
            continue  # head failed to build it; reported as an error instead
        head_cols = set(head.columns.get(model, {}))
        gone = [c for c in base.columns[model] if c not in head_cols]
        if gone:
            removed[model] = gone
    return removed


def compare(base: LineageResult, head: LineageResult) -> CheckReport:
    """Findings for the change from ``base`` to ``head``."""
    report = CheckReport()
    base_graph, head_graph = LineageGraph(base), LineageGraph(head)
    removed = _removed_columns(base, head)
    removed_pairs = {(m, c) for m, cols in removed.items() for c in cols}

    # 1. models the PR breaks
    for model, error in sorted(head.errors.items()):
        reads_removed = sorted(
            f"{t}.{c}" for t, c in base.references.get(model, set()) if (t, c) in removed_pairs
        )
        hint = f" (reads removed column(s): {', '.join(reads_removed)})" if reads_removed else ""
        report.findings.append(Finding("error", model, f"{error}{hint}"))
    for model, reason in sorted(head.skipped.items()):
        lost = tuple(f"{model}.{c}" for c in base.columns.get(model, {}))
        report.findings.append(Finding("error", model, f"cannot be built: {reason}", lost))

    # 2. removed columns and who consumed them
    base_public = base_graph.public_models()
    for model, cols in sorted(removed.items()):
        for col in cols:
            impact = base_graph.impact(f"{model}.{col}")
            impacted = tuple(f"{m}.{c}" for m, cs in impact.downstream.items() for c in cs)
            if model in base_public:
                msg = f"public column `{col}` removed: dashboards or exports reading it will break"
                report.findings.append(Finding("warning", model, msg, impacted))
            elif impact.models:
                msg = f"column `{col}` removed; base consumers: {', '.join(impact.models)}"
                report.findings.append(Finding("info", model, msg, impacted))
            else:
                msg = f"unused column `{col}` removed"
                report.findings.append(Finding("info", model, msg))

    # 3. type changes and additions on columns that still exist
    for model, head_cols in sorted(head.columns.items()):
        if model not in head.project.models:
            continue
        base_cols = base.columns.get(model, {})
        for col, dtype in head_cols.items():
            if col not in base_cols:
                report.findings.append(Finding("info", model, f"new column `{col}` ({dtype})"))
            elif base_cols[col] != dtype:
                impact = base_graph.impact(f"{model}.{col}")
                impacted = tuple(f"{m}.{c}" for m, cs in impact.downstream.items() for c in cs)
                msg = f"type of `{col}` changed {base_cols[col]} -> {dtype}"
                report.findings.append(Finding("warning", model, msg, impacted))

    # 4. public columns whose raw inputs changed (same name, different meaning?)
    for model in sorted(base_public & head_graph.public_models()):
        for col in head.columns.get(model, {}):
            node = f"{model}.{col}"
            if node not in base_graph.columns:
                continue
            before = set(base_graph.root_sources(node))
            after = set(head_graph.root_sources(node))
            if before != after:
                added = ", ".join(sorted(after - before)) or "-"
                dropped = ", ".join(sorted(before - after)) or "-"
                msg = f"lineage of `{col}` changed: +[{added}] -[{dropped}]"
                report.findings.append(Finding("warning", model, msg))
    return report
