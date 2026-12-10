"""Run every Athena SQL file against DuckDB over real ETL output."""

from __future__ import annotations

from datetime import datetime, timedelta

from glue_jobs.clean_trips import run
from scripts.run_local_queries import SQL_DIR, run_queries
from tests.conftest import START


def test_all_queries_run_and_reconcile(raw_dir, tmp_path):
    total = 0
    for offset in range(3):
        m = run(
            str(raw_dir / "trips"),
            str(tmp_path / "trips"),
            str(tmp_path / "q"),
            START + timedelta(days=offset),
            ingested_at=datetime(2026, 12, 1),
        )
        total += sum(v for k, v in m["partitions"].items() if k >= START.isoformat())

    results = run_queries(tmp_path / "trips")
    assert set(results) == {p.stem for p in SQL_DIR.glob("*.sql")}
    assert all(not df.empty for df in results.values())
    # Different aggregations over the same window must agree on the trip count.
    assert results["daily_kpis"]["trips"].sum() == total
    assert results["hourly_demand"]["trips"].sum() == total
    assert results["rider_segments"]["trips"].sum() == total
    assert len(results["top_start_stations"]) == 10
    assert results["hourly_demand"]["start_hour"].between(0, 23).all()
