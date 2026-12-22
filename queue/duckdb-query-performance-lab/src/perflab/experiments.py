"""The four experiments. Each returns plain dicts so results can be dumped to JSON."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path

import duckdb

from perflab import datagen, layouts
from perflab.bench import result_fingerprint, time_query
from perflab.profiling import QueryProfile, plan_operator_names, profile_query
from perflab.queries import FULL_SCAN, POINT_RANGE, PRUNING_QUERIES, STAR_JOIN

ROW_GROUP_SIZES = (10_240, 51_200, 122_880, 491_520)
CODECS = ("uncompressed", "snappy", "zstd")
OPTIMIZER_ABLATIONS = {
    "default": "",
    "no_join_filter_pushdown": "join_filter_pushdown",
    "no_join_filter_pushdown+no_join_order": "join_filter_pushdown,join_order",
    "no_filter_pushdown": "filter_pushdown",
}
# Executing this one would build a cross product of all three tables, so it is only EXPLAINed.
PLAN_ONLY_ABLATION = ("no_filter_pushdown+no_join_order", "filter_pushdown,join_order")


@dataclass(frozen=True)
class LabConfig:
    rows: int = 2_000_000
    seed: int = 42
    data_dir: Path = Path("data")
    repeats: int = 5
    threads: int = 2


def connect(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    return con


def _profile_fields(p: QueryProfile) -> dict:
    files = p.files_scanned
    return {
        "row_groups_scanned": p.row_groups_scanned,
        "row_groups_total": p.row_groups_total,
        "files_scanned": files[0] if files else None,
        "files_total": files[1] if files else None,
        "bytes_read": p.bytes_read,
    }


def run_pruning(con: duckdb.DuckDBPyConnection, root: Path, repeats: int) -> dict:
    """Experiment 1: same queries against four physical layouts of identical data."""
    stats, rows, fingerprints = [], [], {}
    for layout in layouts.PRUNING_LAYOUTS:
        layouts.write_layout(con, layout, root)
        stats.append({**layouts.layout_stats(con, layout, root), "notes": layout.description})
        for qname, template in PRUNING_QUERIES.items():
            sql = template.format(orders=layout.scan_expr(root))
            timing, result = time_query(con, sql, repeats=repeats)
            fingerprints.setdefault(qname, set()).add(result_fingerprint(result))
            rows.append(
                {
                    "query": qname,
                    "layout": layout.name,
                    "median_ms": timing.median_ms,
                    **_profile_fields(profile_query(con, sql)),
                }
            )
    consistent = {q: len(fps) == 1 for q, fps in fingerprints.items()}
    return {"layouts": stats, "queries": rows, "results_identical": consistent}


def run_row_groups(con: duckdb.DuckDBPyConnection, root: Path, repeats: int) -> list[dict]:
    """Experiment 2: row group size trades pruning granularity against per-group overhead."""
    out = []
    for size in ROW_GROUP_SIZES:
        layout = layouts.row_group_layout(size)
        layouts.write_layout(con, layout, root)
        expr = layout.scan_expr(root)
        week_sql = POINT_RANGE.format(orders=expr)
        week_t, _ = time_query(con, week_sql, repeats=repeats)
        full_t, _ = time_query(con, FULL_SCAN.format(orders=expr), repeats=repeats)
        prof = profile_query(con, week_sql)
        s = layouts.layout_stats(con, layout, root)
        out.append(
            {
                "row_group_size": size,
                "row_groups": s["row_groups"],
                "size_mb": s["size_mb"],
                "week_row_groups_scanned": prof.row_groups_scanned,
                "week_median_ms": week_t.median_ms,
                "full_scan_median_ms": full_t.median_ms,
            }
        )
    return out


def run_codecs(con: duckdb.DuckDBPyConnection, root: Path, repeats: int) -> list[dict]:
    """Experiment 3: compression codec vs file size and full-scan speed."""
    out = []
    for codec in CODECS:
        layout = layouts.codec_layout(codec)
        layouts.write_layout(con, layout, root)
        sql = FULL_SCAN.format(orders=layout.scan_expr(root))
        t, _ = time_query(con, sql, repeats=repeats)
        out.append(
            {
                "codec": codec,
                "size_mb": layouts.layout_stats(con, layout, root)["size_mb"],
                "full_scan_median_ms": t.median_ms,
                "bytes_read": profile_query(con, sql).bytes_read,
            }
        )
    return out


def run_optimizer_ablation(
    con: duckdb.DuckDBPyConnection, root: Path, dims: dict[str, str], repeats: int
) -> dict:
    """Experiment 4: switch individual optimizer rules off and watch the plan degrade."""
    orders = layouts.PRUNING_LAYOUTS[1].scan_expr(root)  # date-sorted single file
    sql = STAR_JOIN.format(orders=orders, **dims)
    rows, fingerprints = [], set()
    try:
        for label, disabled in OPTIMIZER_ABLATIONS.items():
            con.execute(f"SET disabled_optimizers = '{disabled}'")
            t, result = time_query(con, sql, repeats=repeats)
            fingerprints.add(result_fingerprint(result))
            prof = profile_query(con, sql)
            rows.append(
                {
                    "config": label,
                    "median_ms": t.median_ms,
                    "rows_scanned": prof.rows_scanned,
                    "join_output_rows": prof.join_rows,
                    "total_operator_rows": prof.total_rows,
                    "joins": " > ".join(prof.join_sequence()),
                }
            )
        label, disabled = PLAN_ONLY_ABLATION
        con.execute(f"SET disabled_optimizers = '{disabled}'")
        plan_only = {
            "config": label,
            "operators": plan_operator_names(con, sql),
        }
        plan_only["has_cross_product"] = "CROSS_PRODUCT" in plan_only["operators"]
    finally:
        con.execute("SET disabled_optimizers = ''")
    return {
        "runs": rows,
        "results_identical": len(fingerprints) == 1,
        "plan_only": plan_only,
    }


def run_all(cfg: LabConfig) -> dict:
    """Generate data, run every experiment, return one JSON-serialisable dict."""
    root = Path(cfg.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    con = connect(cfg.threads)
    data = datagen.generate(cfg.rows, seed=cfg.seed)
    layouts.register(con, data)
    dims = layouts.write_dimensions(con, root)
    results = {
        "meta": {
            "rows": cfg.rows,
            "customers": data.customers.num_rows,
            "products": data.products.num_rows,
            "seed": cfg.seed,
            "repeats": cfg.repeats,
            "threads": cfg.threads,
            "cpu_count": os.cpu_count(),
            "duckdb": duckdb.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
        },
        "pruning": run_pruning(con, root, cfg.repeats),
        "row_groups": run_row_groups(con, root, cfg.repeats),
        "codecs": run_codecs(con, root, cfg.repeats),
        "optimizer": run_optimizer_ablation(con, root, dims, cfg.repeats),
    }
    con.close()
    return results
