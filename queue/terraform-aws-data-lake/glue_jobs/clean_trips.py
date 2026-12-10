"""Glue Python shell job: raw trip CSV -> validated, partitioned Parquet.

Runs unchanged in AWS Glue (Python 3.9, ``--library-set analytics`` provides pandas and
pyarrow) and locally, because all I/O goes through ``pyarrow.fs`` which understands both
``s3://`` URIs and local paths.

Contract per run (one delivery date D):
  * input:      <source>/dt=D/*.csv  - trips that ended on D, all columns as strings
  * output:     <target>/dt=<start date>/part-D.parquet  (start date is D or D-1)
  * quarantine: <quarantine>/dt=D/rejected.parquet with a ``reject_reason`` column
Re-running D replaces exactly the files D wrote before, so runs are idempotent and
late or corrected deliveries never clobber other days' data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import fs as pafs

RAW_COLUMNS = [
    "trip_id",
    "started_at",
    "ended_at",
    "start_station_id",
    "end_station_id",
    "bike_type",
    "user_type",
    "price_eur",
]
# Must match schemas/curated_trips.json (enforced by tests/test_schema_contract.py).
CURATED_SCHEMA = pa.schema(
    [
        ("trip_id", pa.string()),
        ("started_at", pa.timestamp("ms")),
        ("ended_at", pa.timestamp("ms")),
        ("start_station_id", pa.string()),
        ("end_station_id", pa.string()),
        ("bike_type", pa.string()),
        ("user_type", pa.string()),
        ("price_eur", pa.float64()),
        ("duration_min", pa.float64()),
        ("ingested_at", pa.timestamp("ms")),
    ]
)
BIKE_TYPES = {"classic", "ebike"}
USER_TYPES = {"member", "casual"}
MAX_DURATION_MIN = 24 * 60
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# Pure transformation logic (unit-tested without any filesystem)
# ---------------------------------------------------------------------------


def parse_price(values: pd.Series) -> pd.Series:
    """Parse prices that may use a German decimal comma ("2,50") into floats."""
    cleaned = values.str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def transform(raw: pd.DataFrame, run_date: date, ingested_at: datetime) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and type one delivery.

    Returns ``(clean, rejected)``. ``rejected`` keeps the original string values plus a
    ``reject_reason``; each row gets the first rule it violates.
    """
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"raw delivery is missing columns: {missing}")

    df = raw[RAW_COLUMNS].astype("string").apply(lambda s: s.str.strip())
    started = pd.to_datetime(df["started_at"], format=TS_FORMAT, errors="coerce")
    ended = pd.to_datetime(df["ended_at"], format=TS_FORMAT, errors="coerce")
    price = parse_price(df["price_eur"])
    duration = (ended - started).dt.total_seconds() / 60

    required = ["trip_id", "start_station_id", "end_station_id", "bike_type", "user_type"]
    window_start = pd.Timestamp(run_date)
    window_end = window_start + pd.Timedelta(days=1)

    # Ordered rules: (reason, boolean mask of violating rows).
    rules: List[Tuple[str, pd.Series]] = [
        ("missing_required_field", df[required].isna().any(axis=1) | (df[required] == "").any(axis=1)),
        ("unparseable_timestamp", started.isna() | ended.isna()),
        ("end_not_after_start", duration <= 0),
        ("duration_over_24h", duration > MAX_DURATION_MIN),
        ("outside_delivery_window", (ended < window_start) | (ended >= window_end)),
        ("unknown_bike_type", ~df["bike_type"].isin(BIKE_TYPES)),
        ("unknown_user_type", ~df["user_type"].isin(USER_TYPES)),
        ("invalid_price", price.isna() | (price < 0)),
    ]
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    for name, mask in rules:
        reason = reason.mask(reason.isna() & mask.fillna(True).astype(bool), name)

    # Among otherwise valid rows: exact re-sends are dropped silently, and for
    # conflicting rows with the same trip_id the first occurrence wins.
    valid = df[reason.isna()]
    exact_dup = valid.duplicated(keep="first")
    id_dup = valid["trip_id"].duplicated(keep="first") & ~exact_dup
    reason.loc[id_dup[id_dup].index] = "duplicate_trip_id"
    keep = reason.isna() & ~exact_dup.reindex(df.index, fill_value=False)

    rejected = df[reason.notna()].copy()
    rejected["reject_reason"] = reason[reason.notna()]

    clean = pd.DataFrame(
        {
            "trip_id": df.loc[keep, "trip_id"],
            "started_at": started[keep],
            "ended_at": ended[keep],
            "start_station_id": df.loc[keep, "start_station_id"],
            "end_station_id": df.loc[keep, "end_station_id"],
            "bike_type": df.loc[keep, "bike_type"],
            "user_type": df.loc[keep, "user_type"],
            "price_eur": price[keep].astype("float64"),
            "duration_min": duration[keep].round(2),
            "ingested_at": pd.Timestamp(ingested_at.replace(tzinfo=None)),
        }
    ).reset_index(drop=True)
    clean["dt"] = clean["started_at"].dt.strftime("%Y-%m-%d")
    return clean, rejected.reset_index(drop=True)


def to_arrow(clean: pd.DataFrame) -> pa.Table:
    """Cast to the curated schema (ms timestamps keep Athena/Hive happy)."""
    cols = [f.name for f in CURATED_SCHEMA]
    table = pa.Table.from_pandas(clean[cols], preserve_index=False)
    return table.cast(CURATED_SCHEMA, safe=False)


# ---------------------------------------------------------------------------
# I/O (pyarrow filesystem: works for s3:// and local paths)
# ---------------------------------------------------------------------------


def resolve(uri: str) -> Tuple[pafs.FileSystem, str]:
    if "://" not in uri:
        uri = os.path.abspath(uri)
    return pafs.FileSystem.from_uri(uri)


def read_delivery(source: str, run_date: date) -> pd.DataFrame:
    filesystem, base = resolve(source)
    prefix = f"{base.rstrip('/')}/dt={run_date.isoformat()}"
    infos = filesystem.get_file_info(pafs.FileSelector(prefix, allow_not_found=True))
    files = sorted(i.path for i in infos if i.type == pafs.FileType.File and i.path.endswith(".csv"))
    frames = []
    for path in files:
        with filesystem.open_input_stream(path) as stream:
            frames.append(pd.read_csv(stream, dtype=str, keep_default_na=False))
    if not frames:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def write_partitions(clean: pd.DataFrame, target: str, run_date: date) -> Dict[str, int]:
    """Write one Parquet file per start-date partition, replacing this run's old files."""
    filesystem, base = resolve(target)
    base = base.rstrip("/")
    file_name = f"part-{run_date.isoformat()}.parquet"
    # A delivery can only touch partitions D-1 and D (trips last < 24h); clear this
    # run's previous output there first so a corrected re-run leaves no stale rows.
    for day in (run_date - timedelta(days=1), run_date):
        old = f"{base}/dt={day.isoformat()}/{file_name}"
        if filesystem.get_file_info(old).type == pafs.FileType.File:
            filesystem.delete_file(old)

    written: Dict[str, int] = {}
    for dt, part in clean.groupby("dt", sort=True):
        directory = f"{base}/dt={dt}"
        filesystem.create_dir(directory, recursive=True)
        pq.write_table(
            to_arrow(part), f"{directory}/{file_name}", filesystem=filesystem, compression="snappy"
        )
        written[str(dt)] = len(part)
    return written


def write_quarantine(rejected: pd.DataFrame, quarantine: str, run_date: date) -> None:
    filesystem, base = resolve(quarantine)
    path = f"{base.rstrip('/')}/dt={run_date.isoformat()}/rejected.parquet"
    if rejected.empty:
        if filesystem.get_file_info(path).type == pafs.FileType.File:
            filesystem.delete_file(path)
        return
    filesystem.create_dir(path.rsplit("/", 1)[0], recursive=True)
    table = pa.Table.from_pandas(rejected.astype(str), preserve_index=False)
    pq.write_table(table, path, filesystem=filesystem)


def run(
    source: str,
    target: str,
    quarantine: str,
    run_date: date,
    ingested_at: Optional[datetime] = None,
) -> Dict[str, object]:
    """Process one delivery date end to end and return run metrics."""
    ingested_at = ingested_at or datetime.now(timezone.utc)
    raw = read_delivery(source, run_date)
    clean, rejected = transform(raw, run_date, ingested_at)
    partitions = write_partitions(clean, target, run_date)
    write_quarantine(rejected, quarantine, run_date)
    return {
        "run_date": run_date.isoformat(),
        "rows_in": int(len(raw)),
        "rows_out": int(len(clean)),
        "rows_rejected": int(len(rejected)),
        "rows_dropped_exact_duplicates": int(len(raw) - len(clean) - len(rejected)),
        "reject_reasons": {str(k): int(v) for k, v in rejected["reject_reason"].value_counts().items()}
        if not rejected.empty
        else {},
        "partitions": partitions,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean raw bike trips into curated Parquet")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--quarantine", required=True)
    parser.add_argument(
        "--run-date",
        type=date.fromisoformat,
        default=None,
        help="Delivery date YYYY-MM-DD (default: yesterday, UTC)",
    )
    # Glue injects extra arguments (--JOB_NAME, --job-bookmark-option, ...): ignore them.
    args, _unknown = parser.parse_known_args(argv)
    if args.run_date is None:
        args.run_date = datetime.now(timezone.utc).date() - timedelta(days=1)
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    metrics = run(args.source, args.target, args.quarantine, args.run_date)
    print(json.dumps(metrics))  # one JSON line -> easy to query in CloudWatch Logs Insights
    return 0


if __name__ == "__main__":
    sys.exit(main())
