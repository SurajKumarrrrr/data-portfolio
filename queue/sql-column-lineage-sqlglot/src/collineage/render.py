"""Render lineage as JSON, Mermaid diagrams and Markdown reports."""

from __future__ import annotations

import re

from collineage.check import SEVERITIES, CheckReport
from collineage.graph import Impact, LineageGraph

KIND_ARROWS = {"direct": "-->", "rename": "-->", "transform": "==>", "aggregate": "==>"}
ICONS = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}


def _node_id(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def to_json(graph: LineageGraph) -> dict:
    res = graph.result
    return {
        "models": {
            name: {
                "path": str(m.path.relative_to(res.project.root)),
                "layer": m.layer,
                "depends_on": sorted(m.refs),
                "columns": res.columns.get(name, {}),
                "filter_columns": sorted(f"{t}.{c}" for t, c in res.filter_references(name)),
            }
            for name, m in sorted(res.project.models.items())
        },
        "sources": res.project.sources,
        "edges": [
            {"from": e.src, "to": e.dst, "kind": e.kind} for e in res.edges
        ],
        "errors": res.errors,
        "skipped": res.skipped,
        "stats": graph.stats(),
    }


def mermaid_tables(graph: LineageGraph) -> str:
    """Table-level DAG grouped by layer."""
    res = graph.result
    layers: dict[str, list[str]] = {}
    for table in sorted(graph.tables):
        layer = "sources" if table in res.project.sources else res.project.models[table].layer
        layers.setdefault(layer, []).append(table)
    lines = ["flowchart LR"]
    order = ["sources", "staging", "intermediate", "marts"]
    for layer in sorted(layers, key=lambda x: (order.index(x) if x in order else 99, x)):
        lines.append(f"  subgraph {layer}")
        lines.extend(f"    {_node_id(t)}[{t}]" for t in layers[layer])
        lines.append("  end")
    lines.extend(f"  {_node_id(u)} --> {_node_id(v)}" for u, v in sorted(graph.tables.edges))
    return "\n".join(lines)


def mermaid_trace(graph: LineageGraph, column: str) -> str:
    """Column-level upstream trace; thick arrows mark computed (non pass-through) steps."""
    lines = ["flowchart LR"]
    nodes = sorted({n for u, v, _ in graph.trace_edges(column) for n in (u, v)} | {column})
    lines.extend(f'  {_node_id(n)}["{n}"]' for n in nodes)
    for u, v, kind in graph.trace_edges(column):
        lines.append(f"  {_node_id(u)} {KIND_ARROWS[kind]}|{kind}| {_node_id(v)}")
    lines.append(f"  style {_node_id(column)} stroke-width:3px")
    return "\n".join(lines)


def impact_markdown(impact: Impact) -> str:
    lines = [
        f"### Impact of changing `{impact.column}`",
        "",
        f"- downstream columns: **{impact.n_columns}** in **{len(impact.downstream)}** model(s)",
        f"- public (mart) columns affected: **{len(impact.exposed)}**",
        f"- models reading it only in JOIN/WHERE/GROUP BY: "
        f"{', '.join(impact.filter_models) or 'none'}",
        "",
    ]
    if impact.downstream:
        lines += ["| model | affected columns |", "|---|---|"]
        lines += [f"| {m} | {', '.join(cs)} |" for m, cs in impact.downstream.items()]
    return "\n".join(lines)


def check_markdown(report: CheckReport, strict: bool = False) -> str:
    counts = report.counts()
    verdict = "FAILED" if report.failed(strict) else "PASSED"
    lines = [
        f"## Lineage check: {verdict}",
        "",
        " · ".join(f"{ICONS[s]} {counts[s]} {s}(s)" for s in SEVERITIES),
        "",
    ]
    for severity in SEVERITIES:
        for f in report.by_severity(severity):
            lines.append(f"- {ICONS[severity]} **{f.model}**: {f.message}")
            if f.impacted:
                shown = ", ".join(f.impacted[:8])
                more = f" (+{len(f.impacted) - 8} more)" if len(f.impacted) > 8 else ""
                lines.append(f"  - impacted downstream: {shown}{more}")
    if not report.findings:
        lines.append("No lineage changes.")
    return "\n".join(lines)


def lineage_markdown(graph: LineageGraph, focus: list[str]) -> str:
    """Full project report: stats, table DAG, traces and impact for selected columns."""
    s = graph.stats()
    res = graph.result
    kinds = ", ".join(f"{k}: {v}" for k, v in s["edges_by_kind"].items())
    lines = [
        "# Column lineage report",
        "",
        f"- models: **{s['models']}**, sources: **{s['sources']}**",
        f"- columns: **{s['model_columns']}** model columns, **{s['source_columns']}** source "
        "columns",
        f"- column edges: **{s['edges']}** ({kinds})",
        f"- resolved in **{s['seconds']} s**; errors: {len(res.errors)}, skipped: "
        f"{len(res.skipped)}",
        f"- longest column path ({len(s['longest_path'])} hops): "
        + " → ".join(f"`{n}`" for n in s["longest_path"]),
        "",
        "## Table DAG",
        "",
        "```mermaid",
        mermaid_tables(graph),
        "```",
        "",
    ]
    for col in focus:
        lines += [
            f"## Trace: `{col}`",
            "",
            "Raw inputs: " + ", ".join(f"`{c}`" for c in graph.root_sources(col)),
            "",
            "```mermaid",
            mermaid_trace(graph, col),
            "```",
            "",
        ]
    lines += ["## Hygiene", ""]
    unused = graph.unused_source_columns()
    dead = graph.dead_end_columns()
    lines.append(f"- source columns never read ({len(unused)}): "
                 + (", ".join(f"`{c}`" for c in unused) or "none"))
    lines.append(f"- internal model columns nobody reads ({len(dead)}): "
                 + (", ".join(f"`{c}`" for c in dead) or "none"))
    no_up = s["columns_without_upstream"]
    lines.append(f"- columns with no upstream column, e.g. `count(*)` ({len(no_up)}): "
                 + (", ".join(f"`{c}`" for c in no_up) or "none"))
    return "\n".join(lines) + "\n"
