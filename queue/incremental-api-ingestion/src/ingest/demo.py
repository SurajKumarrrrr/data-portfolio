"""Offline end-to-end demo against the fake API (deterministic, no network).

Scenario: one full load, then 8 hourly incremental runs while the source keeps changing.
The source injects 503s, 429s and late-arriving rows; run #4 crashes after 2 pages and is
resumed. Afterwards the DuckDB table is reconciled against the source of truth, and the same
scenario is replayed with ``lookback=0`` and as a naive daily full reload for comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import httpx

from ingest.http_client import ApiClient, RetryPolicy
from ingest.pipeline import RunResult, run_incremental
from ingest.reconcile import ReconcileReport, reconcile
from ingest.sink import DuckDBSink
from ingest.source_api import FakeOrdersAPI
from ingest.state import StateStore

CYCLES = 8
CRASH_CYCLE = 4


class SimulatedCrash(RuntimeError):
    pass


def make_api(seed: int = 42) -> FakeOrdersAPI:
    return FakeOrdersAPI(
        seed=seed,
        n_initial=5000,
        failure_rate=0.08,
        rate_limit_rate=0.04,
        late_arrival_rate=0.05,
        max_lateness=timedelta(minutes=10),
    )


def simulate(workdir: Path, lookback: timedelta, crash: bool = True) -> dict:
    """Run the full scenario and return metrics."""
    if workdir.exists():
        shutil.rmtree(workdir)
    api = make_api()
    slept: list[float] = []
    client = ApiClient(
        "http://fake-api",
        transport=httpx.MockTransport(api.handle),
        policy=RetryPolicy(max_attempts=8),
        sleep=slept.append,  # record backoff instead of actually sleeping
    )
    sink = DuckDBSink(workdir / "orders.duckdb")
    store = StateStore(workdir / "state.json")
    runs: list[RunResult] = [run_incremental(client, sink, store, lookback=lookback)]
    crashes = 0

    for cycle in range(1, CYCLES + 1):
        api.advance(minutes=60, n_new=250, n_updates=400)
        hook = None
        if crash and cycle == CRASH_CYCLE:

            def hook(page_no: int) -> None:
                if page_no == 2:
                    raise SimulatedCrash("process killed after page 2")

        try:
            runs.append(
                run_incremental(client, sink, store, lookback=lookback, on_page_committed=hook)
            )
        except SimulatedCrash:
            crashes += 1
            runs.append(run_incremental(client, sink, store, lookback=lookback))

    report: ReconcileReport = reconcile(api.snapshot(), sink.snapshot())
    metrics = {
        "lookback_min": lookback.total_seconds() / 60,
        "runs": [asdict(r) for r in runs],
        "records_fetched_total": sum(r.fetched for r in runs),
        "api_requests": api.request_count,
        "api_errors_injected": api.error_count,
        "client_retries": client.stats["retries"],
        "simulated_backoff_s": round(sum(slept), 1),
        "late_events_in_source": api.late_events,
        "crashes": crashes,
        "reconcile": asdict(report) | {"ok": report.ok},
    }
    sink.close()
    client.close()
    return metrics


def full_reload_cost() -> int:
    """Records a naive 'reload everything every hour' strategy would transfer."""
    api = make_api()
    total = len(api.records)
    for _ in range(CYCLES):
        api.advance(minutes=60, n_new=250, n_updates=400)
        total += len(api.records)
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", help="output directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    out = Path(args.out)

    main_run = simulate(out / "lookback15", timedelta(minutes=15))
    no_lookback = simulate(out / "lookback0", timedelta(0), crash=False)
    reload_records = full_reload_cost()

    print("run  mode         pages  fetched  inserted  updated  unchanged  retries")
    for i, r in enumerate(main_run["runs"]):
        print(
            f"{i:>3}  {r['mode']:<11} {r['pages']:>6} {r['fetched']:>8} {r['inserted']:>9} "
            f"{r['updated']:>8} {r['unchanged']:>10} {r['retries']:>8}"
        )
    print()
    rec = main_run["reconcile"]
    print(
        f"Reconcile (lookback 15 min): source={rec['source_rows']} target={rec['target_rows']} "
        f"missing={rec['missing']} stale={rec['stale']} extra={rec['extra']} ok={rec['ok']}"
    )
    rec0 = no_lookback["reconcile"]
    print(
        f"Reconcile (lookback  0 min): missing={rec0['missing']} stale={rec0['stale']} "
        f"ok={rec0['ok']}"
    )
    print(
        f"API requests={main_run['api_requests']} injected errors="
        f"{main_run['api_errors_injected']} client retries={main_run['client_retries']} "
        f"simulated backoff={main_run['simulated_backoff_s']}s crashes={main_run['crashes']}"
    )
    print(
        f"Records transferred: incremental={main_run['records_fetched_total']} "
        f"vs hourly full reload={reload_records} "
        f"({reload_records / main_run['records_fetched_total']:.1f}x more)"
    )
    summary = {"lookback_15": main_run, "lookback_0": no_lookback,
               "full_reload_records": reload_records}
    (out / "report.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
