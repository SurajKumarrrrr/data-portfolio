"""Command line interface: ``python -m collineage <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from collineage.check import compare
from collineage.graph import LineageGraph
from collineage.lineage import build_lineage
from collineage.project import apply_overlay, load_project
from collineage.render import (
    check_markdown,
    impact_markdown,
    lineage_markdown,
    mermaid_trace,
    to_json,
)
from collineage.verify import verify_with_duckdb


def _graph(project_dir: str) -> LineageGraph:
    return LineageGraph(build_lineage(load_project(project_dir)))


def _emit(text: str, out: str | None) -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    print(text)


def cmd_build(args: argparse.Namespace) -> int:
    graph = _graph(args.project)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lineage.json").write_text(json.dumps(to_json(graph), indent=2))
    (out / "lineage.md").write_text(lineage_markdown(graph, args.focus))
    stats = graph.stats()
    print(
        f"{stats['models']} models, {stats['model_columns']} columns, {stats['edges']} column "
        f"edges in {stats['seconds']} s -> {out}/lineage.json, {out}/lineage.md"
    )
    for model, err in graph.result.errors.items():
        print(f"ERROR {model}: {err}", file=sys.stderr)
    return 0 if graph.result.ok else 1


def cmd_trace(args: argparse.Namespace) -> int:
    graph = _graph(args.project)
    print("raw inputs:", ", ".join(graph.root_sources(args.column)) or "none")
    print(mermaid_trace(graph, args.column))
    return 0


def cmd_impact(args: argparse.Namespace) -> int:
    _emit(impact_markdown(_graph(args.project).impact(args.column)), args.out)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    base = build_lineage(load_project(args.base))
    with tempfile.TemporaryDirectory() as tmp:
        head_dir = args.head
        if args.overlay:
            head_dir = str(apply_overlay(Path(args.base), Path(args.overlay), Path(tmp) / "head"))
        head = build_lineage(load_project(head_dir))
    report = compare(base, head)
    _emit(check_markdown(report, args.strict), args.out)
    return 1 if report.failed(args.strict) else 0


def cmd_verify(args: argparse.Namespace) -> int:
    result = build_lineage(load_project(args.project))
    rep = verify_with_duckdb(result)
    print(
        f"DuckDB verification: column names match for {rep.names_match}/{rep.models_checked} "
        f"models, types match for {rep.types_match}/{rep.columns_checked} columns"
    )
    for m in rep.mismatches:
        print("  mismatch:", m)
    return 0 if rep.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="collineage", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="extract lineage, write lineage.json + lineage.md")
    p.add_argument("project")
    p.add_argument("--out", default="reports")
    p.add_argument("--focus", nargs="*", default=[], help="columns to trace in the report")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("trace", help="upstream lineage of one column as Mermaid")
    p.add_argument("project")
    p.add_argument("column", help="table.column, e.g. fct_orders.order_total")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("impact", help="downstream impact of changing one column")
    p.add_argument("project")
    p.add_argument("column")
    p.add_argument("--out")
    p.set_defaults(func=cmd_impact)

    p = sub.add_parser("check", help="CI check: compare base project with a PR")
    p.add_argument("--base", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--head", help="full project directory of the PR")
    group.add_argument("--overlay", help="directory with only the changed files")
    p.add_argument("--strict", action="store_true", help="fail on warnings too")
    p.add_argument("--out", help="also write the Markdown report here (e.g. PR comment)")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("verify", help="compare inferred schemas with DuckDB")
    p.add_argument("project")
    p.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyError as err:
        print(f"error: {err.args[0]}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
