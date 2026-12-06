"""Command-line interface: ``dataprof FILE [options]``."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from dataprof import __version__
from dataprof.alerts import (
    SEVERITY_ORDER,
    Alert,
    attach,
    evaluate,
    filter_alerts,
    worst_severity,
)
from dataprof.io import UnsupportedFileError, load_table
from dataprof.profile import TableProfile, profile_table
from dataprof.report import write_html, write_json

EXIT_OK = 0
EXIT_ALERTS = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="dataprof",
        description="Profile a CSV/Parquet file and write an HTML (and optional JSON) report.",
    )
    parser.add_argument("file", type=Path, help="input .csv, .tsv or .parquet file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="HTML report path (default: <file stem>_profile.html next to the input)",
    )
    parser.add_argument("--json", type=Path, default=None, help="also write a JSON profile")
    parser.add_argument("--no-html", action="store_true", help="skip the HTML report")
    parser.add_argument(
        "--sample", type=int, default=None, metavar="N",
        help="profile a reproducible random sample of N rows",
    )
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    parser.add_argument("--sep", default=None, help="CSV delimiter (default: , or tab for .tsv)")
    parser.add_argument("--bins", type=int, default=20, help="histogram bins (default 20)")
    parser.add_argument(
        "--fail-on", choices=list(SEVERITY_ORDER), default=None,
        help="exit with code 1 if any alert of this severity or worse is found (CI gate)",
    )
    parser.add_argument(
        "--ignore", action="append", default=[], metavar="RULE[:COLUMN]",
        help="suppress an accepted alert, e.g. --ignore missing:review_text (repeatable)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="only print errors")
    parser.add_argument("--version", action="version", version=f"dataprof {__version__}")
    return parser


def format_summary(profile: TableProfile, alerts: list[Alert], seconds: float) -> str:
    """Compact terminal summary of the profile."""
    lines = [
        f"{profile.source}: {profile.total_rows:,} rows × {profile.n_columns} columns "
        f"({seconds:.2f}s{', sampled' if profile.sampled else ''})",
        f"  missing cells {profile.missing_cells_pct}% · duplicate rows "
        f"{profile.duplicate_rows} · types "
        + ", ".join(f"{k}={v}" for k, v in profile.type_counts.items()),
    ]
    counts = {s: sum(a.severity == s for a in alerts) for s in SEVERITY_ORDER}
    lines.append(
        f"  alerts: {counts['error']} error, {counts['warning']} warning, {counts['info']} info"
    )
    for a in alerts:
        if a.severity != "info":
            col = f"[{a.column}] " if a.column else ""
            lines.append(f"    {a.severity.upper():7} {col}{a.message}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    start = time.perf_counter()
    try:
        table = load_table(args.file, sample_rows=args.sample, seed=args.seed, sep=args.sep)
    except FileNotFoundError:
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return EXIT_USAGE
    except UnsupportedFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    profile = profile_table(table, bins=args.bins)
    try:
        alerts = filter_alerts(evaluate(profile), args.ignore)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    attach(profile, alerts)
    elapsed = time.perf_counter() - start

    written: list[Path] = []
    if not args.no_html:
        out = args.output or args.file.with_name(f"{args.file.stem}_profile.html")
        written.append(write_html(profile, out))
    if args.json:
        written.append(write_json(profile, args.json))

    if not args.quiet:
        print(format_summary(profile, alerts, elapsed))
        for p in written:
            print(f"  wrote {p}")

    if args.fail_on:
        worst = worst_severity(alerts)
        if worst and SEVERITY_ORDER[worst] >= SEVERITY_ORDER[args.fail_on]:
            if not args.quiet:
                print(f"  failing: found '{worst}' alert(s) (--fail-on {args.fail_on})")
            return EXIT_ALERTS
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
