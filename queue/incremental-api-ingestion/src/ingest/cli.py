"""Run one incremental ingestion against a real HTTP endpoint.

    python -m ingest.cli --base-url http://127.0.0.1:8000 --db data/orders.duckdb
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from datetime import timedelta

from ingest.http_client import ApiClient
from ingest.pipeline import run_incremental
from ingest.sink import DuckDBSink
from ingest.state import StateStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--path", default="/orders")
    parser.add_argument("--db", default="data/orders.duckdb")
    parser.add_argument("--state", default="data/state.json")
    parser.add_argument("--page-size", type=int, default=200)
    parser.add_argument("--lookback-min", type=float, default=15)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    sink = DuckDBSink(args.db)
    with ApiClient(args.base_url) as client:
        result = run_incremental(
            client,
            sink,
            StateStore(args.state),
            path=args.path,
            page_size=args.page_size,
            lookback=timedelta(minutes=args.lookback_min),
        )
    print(json.dumps(asdict(result), indent=2))
    print(f"rows in orders table: {sink.row_count()}")
    sink.close()


if __name__ == "__main__":
    main()
