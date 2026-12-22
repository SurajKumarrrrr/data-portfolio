"""Render lab results as Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path

HEADLINES = [
    ("one_week", "flat_unsorted", "flat_sorted_date", "row_groups_scanned"),
    ("one_week", "flat_unsorted", "flat_sorted_date", "median_ms"),
    ("one_customer", "flat_sorted_date", "flat_sorted_customer", "row_groups_scanned"),
    ("one_customer", "flat_sorted_date", "flat_sorted_customer", "median_ms"),
    ("month_by_partition", "flat_unsorted", "hive_year_month", "median_ms"),
]


def _fmt(v: object) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def table(rows: list[dict], columns: list[str] | None = None) -> str:
    """A GitHub-flavoured Markdown table from a list of dicts."""
    if not rows:
        return "_no rows_\n"
    cols = columns or list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _ratio(rows: list[dict], query: str, slow: str, fast: str, key: str) -> str:
    by = {r["layout"]: r for r in rows if r["query"] == query}
    a, b = by[slow][key], by[fast][key]
    return "n/a" if not b else f"{a / b:,.1f}x"


def render(results: dict) -> str:
    m = results["meta"]
    pr = results["pruning"]
    q = pr["queries"]
    opt = results["optimizer"]
    parts = [
        "# DuckDB query performance lab – results\n",
        f"Synthetic data: {m['rows']:,} orders, {m['customers']:,} customers, "
        f"{m['products']:,} products (seed {m['seed']}). DuckDB {m['duckdb']}, "
        f"{m['threads']} threads on {m['cpu_count']} CPUs, Python {m['python']}, "
        f"{m['platform']}. Timings are warm-cache medians of {m['repeats']} runs.\n",
        "## 1. Layout and pruning\n",
        table(pr["layouts"]),
        table(
            q,
            ["query", "layout", "median_ms", "row_groups_scanned",
             "row_groups_total", "files_scanned", "files_total", "bytes_read"],
        ),
        "Results identical across layouts: "
        + ", ".join(f"{k}={_fmt(v)}" for k, v in pr["results_identical"].items())
        + "\n",
        "Headline ratios (worse layout / better layout):\n",
        *[
            f"- {query} {key}: {slow} / {fast} = {_ratio(q, query, slow, fast, key)}"
            for query, slow, fast, key in HEADLINES
        ],
        "",
        "## 2. Row group size (date-sorted file)\n",
        table(results["row_groups"]),
        "## 3. Compression codec (date-sorted file)\n",
        table(results["codecs"]),
        "## 4. Optimizer ablation on a 3-table star join\n",
        table(opt["runs"]),
        f"Results identical across optimizer settings: {_fmt(opt['results_identical'])}\n",
        f"EXPLAIN only, `{opt['plan_only']['config']}`: plan contains CROSS_PRODUCT = "
        f"{_fmt(opt['plan_only']['has_cross_product'])} (not executed).\n",
    ]
    return "\n".join(parts)


def write(results: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    md_path = out_dir / "results.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path.write_text(render(results), encoding="utf-8")
    return json_path, md_path
