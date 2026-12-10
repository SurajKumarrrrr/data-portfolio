"""Deterministic generator for raw bike-sharing trip deliveries (synthetic data).

Each delivery date D gets one CSV at ``<out>/trips/dt=D/trips.csv`` holding the trips
that *ended* on D, the way a vendor would drop a daily export into the raw bucket.
About 4% of rows are deliberately broken (bad timestamps, unknown categories,
duplicates, negative prices, ...) so the ETL's validation has something to catch.
Prices use a German decimal comma ("2,50"), as many local exports do.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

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
STATIONS = [f"FFM-{i:03d}" for i in range(1, 41)]
# Station popularity follows a gentle power law (a few hubs, a long tail).
STATION_P = 1 / np.arange(1, len(STATIONS) + 1) ** 0.7
STATION_P = STATION_P / STATION_P.sum()
# Relative demand per hour of day: commute peaks at 8h and 17-18h.
HOUR_WEIGHTS = np.array([1, 0.5, 0.3, 0.3, 0.4, 1, 3, 7, 9, 5, 4, 4, 5, 5, 4, 5, 7, 9, 8, 6, 4, 3, 2, 1.5])
DIRT_KINDS = [
    "bad_timestamp",
    "end_before_start",
    "missing_station",
    "unknown_bike_type",
    "negative_price",
    "duplicate",
]


def price_for(duration_min: float, bike_type: str, user_type: str) -> float:
    """Tariff: 1 EUR per started 15 min (e-bike 2 EUR); members ride 30 min free."""
    billable = duration_min - 30 if user_type == "member" else duration_min
    if billable <= 0:
        return 0.0
    blocks = int(np.ceil(billable / 15))
    return float(blocks * (2.0 if bike_type == "ebike" else 1.0))


def _fmt_ts(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def generate_day(day: date, n_trips: int, rng: np.random.Generator, dirt_rate: float) -> list[dict]:
    """Return raw rows for trips ending on ``day`` (strings only, like a CSV export)."""
    hour_p = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
    rows: list[dict] = []
    midnight = datetime(day.year, day.month, day.day)
    for i in range(n_trips):
        end = midnight + timedelta(hours=int(rng.choice(24, p=hour_p)), seconds=int(rng.integers(0, 3600)))
        duration = float(np.clip(rng.lognormal(mean=2.6, sigma=0.6), 2, 240))
        start = end - timedelta(minutes=duration)
        bike = "ebike" if rng.random() < 0.35 else "classic"
        user = "member" if rng.random() < 0.6 else "casual"
        start_station, end_station = rng.choice(STATIONS, size=2, p=STATION_P)
        price = price_for(duration, bike, user)
        rows.append(
            {
                "trip_id": f"T{day:%Y%m%d}-{i:05d}",
                "started_at": _fmt_ts(start),
                "ended_at": _fmt_ts(end),
                "start_station_id": str(start_station),
                "end_station_id": str(end_station),
                "bike_type": bike,
                "user_type": user,
                "price_eur": f"{price:.2f}".replace(".", ","),
            }
        )

    n_dirty = int(round(n_trips * dirt_rate))
    for idx in rng.choice(len(rows), size=n_dirty, replace=False):
        kind = DIRT_KINDS[int(rng.integers(len(DIRT_KINDS)))]
        row = rows[int(idx)]
        if kind == "bad_timestamp":
            row["started_at"] = "31.02.2026 25:61"
        elif kind == "end_before_start":
            row["started_at"], row["ended_at"] = row["ended_at"], row["started_at"]
        elif kind == "missing_station":
            row["start_station_id"] = ""
        elif kind == "unknown_bike_type":
            row["bike_type"] = "tandem"
        elif kind == "negative_price":
            row["price_eur"] = "-3,00"
        else:  # duplicate: the vendor re-sent the same trip id with a different price
            rows.append({**row, "price_eur": "99,00"})
    return rows


def generate(
    out_dir: Path,
    start: date,
    days: int,
    trips_per_day: int = 2000,
    dirt_rate: float = 0.04,
    seed: int = 42,
) -> list[Path]:
    """Write ``days`` daily CSV deliveries under ``out_dir/trips`` and return their paths."""
    rng = np.random.default_rng(seed)
    paths = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        # Weekends see ~25% fewer trips.
        n = int(trips_per_day * (0.75 if day.weekday() >= 5 else 1.0))
        rows = generate_day(day, n, rng, dirt_rate)
        path = out_dir / "trips" / f"dt={day.isoformat()}" / "trips.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 16))
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--trips-per-day", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    paths = generate(args.out, args.start, args.days, args.trips_per_day, seed=args.seed)
    print(f"wrote {len(paths)} raw deliveries to {args.out / 'trips'}")


if __name__ == "__main__":
    main()
