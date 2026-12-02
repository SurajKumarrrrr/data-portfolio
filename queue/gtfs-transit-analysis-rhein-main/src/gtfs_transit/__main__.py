"""Command line entry point: python -m gtfs_transit {generate,validate,run}."""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

from gtfs_transit.feed import load_feed
from gtfs_transit.pipeline import RunConfig, run
from gtfs_transit.synthetic import BBOX, write_feed
from gtfs_transit.validate import has_errors, validate_feed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gtfs_transit", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="write the synthetic Rhein-Main GTFS feed")
    gen.add_argument("--out", type=Path, default=Path("data/rmst_gtfs"))

    val = sub.add_parser("validate", help="validate a GTFS directory or zip")
    val.add_argument("feed", type=Path)

    r = sub.add_parser("run", help="run the full analysis")
    r.add_argument("--feed", type=Path, default=Path("data/rmst_gtfs"),
                   help="GTFS dir or .zip (synthetic feed is generated if missing)")
    r.add_argument("--out", type=Path, default=Path("reports"))
    r.add_argument("--date", type=dt.date.fromisoformat, default=dt.date(2026, 12, 9))
    r.add_argument("--compare-date", type=dt.date.fromisoformat,
                   default=dt.date(2026, 12, 13))
    r.add_argument("--origin", default="Frankfurt Hbf")
    r.add_argument("--depart", default="08:00")
    r.add_argument("--clip", action="store_true",
                   help="clip a larger (e.g. Germany-wide) feed to the Rhein-Main bbox")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "generate":
        print(f"Wrote synthetic feed to {write_feed(args.out)}")
        return 0
    if args.cmd == "validate":
        issues = validate_feed(load_feed(args.feed), BBOX)
        for i in issues:
            print(f"[{i.severity}] {i.check}: {i.message}")
        print("OK" if not issues else f"{len(issues)} issue(s)")
        return 1 if has_errors(issues) else 0

    cfg = RunConfig(feed=args.feed, out_dir=args.out, date=args.date,
                    compare_date=args.compare_date, origin=args.origin, depart=args.depart,
                    clip=args.clip)
    summary = run(cfg)
    print((cfg.out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0 if summary else 1


if __name__ == "__main__":
    sys.exit(main())
