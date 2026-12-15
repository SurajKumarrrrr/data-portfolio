"""Command line entry point: ``pitfs demo`` and ``pitfs get-online``."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from pitfs.online_store import OnlineStore
from pitfs.pipeline import run_demo
from pitfs.registry import ALL_VIEWS, get_view


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pitfs", description="Point-in-time correct mini feature store")
    sub = parser.add_subparsers(dest="cmd", required=True)

    demo = sub.add_parser("demo", help="run the end-to-end demo on synthetic data")
    demo.add_argument("--out", default="reports")
    demo.add_argument("--offline-db", default="data/offline.duckdb")
    demo.add_argument("--online-db", default="data/online.sqlite")
    demo.add_argument("--customers", type=int, default=2000)
    demo.add_argument("--seed", type=int, default=42)

    get = sub.add_parser("get-online", help="look up online features for entities")
    get.add_argument("ids", nargs="+")
    get.add_argument("--online-db", default="data/online.sqlite")
    get.add_argument("--now", default="2026-01-01T00:00:00", help="ISO timestamp used for TTL checks")
    get.add_argument("--views", nargs="*", default=[v.name for v in ALL_VIEWS])

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        results = run_demo(Path(args.out), args.offline_db, args.online_db, args.customers, args.seed)
        print((Path(args.out) / "results.md").read_text())
        return 0 if results["online"]["skew"]["mismatches"] == 0 else 1

    store = OnlineStore(args.online_db)
    rows = store.get_online_features(args.ids, [get_view(v) for v in args.views], datetime.fromisoformat(args.now))
    print(json.dumps(rows, indent=2, default=str))
    store.close()
    return 0
