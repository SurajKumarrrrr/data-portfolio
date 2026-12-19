"""End-to-end run: simulate N days of source extracts, load the vault, build marts, report."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

from datavault.business_vault import build_business_vault
from datavault.checks import CheckResult, run_checks
from datavault.generate import SourceSimulator
from datavault.loader import load_batch
from datavault.model import HUBS, LINKS, SATELLITES, SOURCES, create_raw_vault


def collect_metrics(con: duckdb.DuckDBPyConnection) -> dict:
    """Numbers for the report, all computed from the vault itself."""
    tables = [e.name for e in (*HUBS, *LINKS, *SATELLITES)] + ["pit_customer", "mart_order_lines"]
    counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchall()[0][0] for t in tables}

    staged_vs_inserted = con.execute(
        """
        SELECT target, sum(rows_staged) AS staged, sum(rows_inserted) AS inserted
        FROM load_audit WHERE target LIKE 'sat_%' GROUP BY target ORDER BY target
        """
    ).fetchall()

    versions = {}
    for sat in SATELLITES:
        avg_, max_ = con.execute(
            f"SELECT avg(n), max(n) FROM (SELECT count(*) AS n FROM {sat.name} "
            f"GROUP BY {sat.parent_hash_key})"
        ).fetchall()[0]
        versions[sat.name] = (round(float(avg_), 3), int(max_))

    drift = con.execute(
        """
        SELECT count(*) AS lines,
               count(*) FILTER (WHERE segment_at_order <> segment_current) AS seg_diff,
               count(*) FILTER (WHERE city_at_order <> city_current) AS city_diff
        FROM mart_order_lines
        """
    ).fetchall()[0]

    revenue_by_segment = con.execute(
        """
        WITH at_order AS (
            SELECT segment_at_order AS segment, sum(revenue) AS rev
            FROM mart_order_lines WHERE status <> 'cancelled' GROUP BY 1
        ), cur AS (
            SELECT segment_current AS segment, sum(revenue) AS rev
            FROM mart_order_lines WHERE status <> 'cancelled' GROUP BY 1
        )
        SELECT segment, at_order.rev, cur.rev
        FROM at_order FULL JOIN cur USING (segment) ORDER BY segment
        """
    ).fetchall()

    statuses = con.execute(
        "SELECT status, count(*) FROM bv_order_current GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()

    return {
        "counts": counts,
        "staged_vs_inserted": staged_vs_inserted,
        "versions": versions,
        "attribution": {"lines": drift[0], "segment_diff": drift[1], "city_diff": drift[2]},
        "revenue_by_segment": revenue_by_segment,
        "statuses": statuses,
    }


def run(days: int, seed: int, db_path: str, out_dir: str | None = None) -> dict:
    """Run the full pipeline and return metrics (also written to ``out_dir/summary.md``)."""
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(db_path).unlink(missing_ok=True)
    con = duckdb.connect(db_path)
    create_raw_vault(con)

    batches = SourceSimulator(seed=seed).batches(days)
    started = time.perf_counter()
    raw_rows = 0
    for batch in batches:
        for source in SOURCES:
            frame = batch.extracts()[source.name]
            raw_rows += len(frame)
            load_batch(con, source.name, frame, batch.load_dts)
    load_seconds = time.perf_counter() - started

    build_business_vault(con)
    metrics = collect_metrics(con)

    # Idempotency proof: re-deliver the last day's extracts. Nothing may be inserted.
    replay_inserted = sum(
        load_batch(con, s.name, batches[-1].extracts()[s.name], batches[-1].load_dts).total_inserted
        for s in SOURCES
    )
    checks = run_checks(con)
    metrics.update(
        days=days,
        seed=seed,
        raw_rows=raw_rows,
        load_seconds=round(load_seconds, 2),
        replay_inserted=replay_inserted,
        checks=checks,
    )
    con.close()

    report = render_report(metrics)
    print(report)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "summary.md").write_text(report, encoding="utf-8")
    return metrics


def render_report(m: dict) -> str:
    checks: list[CheckResult] = m["checks"]
    lines = [
        f"# Data Vault load summary ({m['days']} days, seed {m['seed']}, synthetic data)",
        "",
        f"- Source rows processed: {m['raw_rows']:,} in {m['load_seconds']} s "
        f"({m['days'] * len(SOURCES)} batches)",
        f"- Rows inserted when re-delivering the last batch: {m['replay_inserted']}",
        f"- Integrity checks passed: {sum(c.passed for c in checks)}/{len(checks)}",
        "",
        "## Table sizes",
        "",
        "| table | rows |",
        "|---|---:|",
        *[f"| {t} | {n:,} |" for t, n in m["counts"].items()],
        "",
        "## Satellite delta detection",
        "",
        "| satellite | source rows | rows inserted | not inserted (dupes + unchanged) "
        "| avg / max versions |",
        "|---|---:|---:|---:|---|",
    ]
    for target, staged, inserted in m["staged_vs_inserted"]:
        avg_, max_ = m["versions"][target]
        skipped = 1 - inserted / staged if staged else 0
        lines.append(
            f"| {target} | {staged:,} | {inserted:,} | {skipped:.1%} | {avg_} / {max_} |"
        )
    a = m["attribution"]
    lines += [
        "",
        "## As-of vs current attribution (mart_order_lines)",
        "",
        f"- Order lines: {a['lines']:,}",
        f"- Lines whose customer segment changed after the order: {a['segment_diff']:,}",
        f"- Lines whose customer city changed after the order: {a['city_diff']:,}",
        "",
        "| segment | revenue (as of order) | revenue (current attributes) |",
        "|---|---:|---:|",
        *[
            f"| {seg} | {float(asof or 0):,.2f} | {float(cur or 0):,.2f} |"
            for seg, asof, cur in m["revenue_by_segment"]
        ],
        "",
        "## Current order status",
        "",
        *[f"- {status}: {n:,}" for status, n in m["statuses"]],
    ]
    failed = [c for c in checks if not c.passed]
    if failed:
        lines += ["", "## FAILED checks", "", *[f"- {c.name}: {c.violations}" for c in failed]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--db", default="data/vault.duckdb")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args(argv)
    metrics = run(args.days, args.seed, args.db, args.out)
    if not all(c.passed for c in metrics["checks"]) or metrics["replay_inserted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
