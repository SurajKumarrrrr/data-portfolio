from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pyarrow.parquet as pq

from glue_jobs.clean_trips import main, parse_args, run
from tests.conftest import START

INGESTED = datetime(2026, 12, 1, 3, 15)


def _run(raw_dir, tmp_path, day):
    return run(
        str(raw_dir / "trips"),
        str(tmp_path / "curated" / "trips"),
        str(tmp_path / "curated" / "quarantine"),
        day,
        ingested_at=INGESTED,
    )


def _curated_rows(tmp_path) -> int:
    return sum(pq.read_metadata(p).num_rows for p in (tmp_path / "curated" / "trips").rglob("*.parquet"))


def test_run_writes_partitions_and_quarantine(raw_dir, tmp_path):
    metrics = _run(raw_dir, tmp_path, START + timedelta(days=1))
    assert (
        metrics["rows_in"]
        == metrics["rows_out"] + metrics["rows_rejected"] + metrics["rows_dropped_exact_duplicates"]
    )
    assert metrics["rows_rejected"] > 0
    assert set(metrics["partitions"]) <= {"2026-11-16", "2026-11-17"}
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.parquet"))
    assert "curated/trips/dt=2026-11-17/part-2026-11-17.parquet" in files
    assert "curated/quarantine/dt=2026-11-17/rejected.parquet" in files
    rejected = pd.read_parquet(tmp_path / "curated/quarantine/dt=2026-11-17/rejected.parquet")
    assert sum(metrics["reject_reasons"].values()) == len(rejected)


def test_rerun_is_idempotent(raw_dir, tmp_path):
    for offset in range(3):
        _run(raw_dir, tmp_path, START + timedelta(days=offset))
    rows_before = _curated_rows(tmp_path)
    _run(raw_dir, tmp_path, START + timedelta(days=1))
    assert _curated_rows(tmp_path) == rows_before


def test_corrected_redelivery_leaves_no_stale_rows(raw_dir, tmp_path):
    day = START + timedelta(days=2)
    _run(raw_dir, tmp_path, day)
    # Vendor re-sends the day with only the first 10 trips.
    csv = raw_dir / "trips" / f"dt={day.isoformat()}" / "trips.csv"
    pd.read_csv(csv, dtype=str, keep_default_na=False).head(10).to_csv(csv, index=False)
    metrics = _run(raw_dir, tmp_path, day)
    assert _curated_rows(tmp_path) == metrics["rows_out"] <= 10


def test_missing_delivery_is_a_noop(tmp_path):
    metrics = _run(tmp_path / "raw", tmp_path, START)
    assert metrics["rows_in"] == 0 and metrics["partitions"] == {}


def test_parse_args_ignores_glue_extras_and_defaults_to_yesterday():
    args = parse_args(["--source", "s", "--target", "t", "--quarantine", "q", "--JOB_NAME", "x"])
    assert args.run_date < datetime.now().date()


def test_main_cli(raw_dir, tmp_path, capsys):
    code = main(
        [
            "--source",
            str(raw_dir / "trips"),
            "--target",
            str(tmp_path / "out"),
            "--quarantine",
            str(tmp_path / "q"),
            "--run-date",
            START.isoformat(),
        ]
    )
    assert code == 0
    assert '"rows_out"' in capsys.readouterr().out
