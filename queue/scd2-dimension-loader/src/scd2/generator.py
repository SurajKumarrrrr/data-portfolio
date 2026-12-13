"""Deterministic generator of daily full snapshots of a (synthetic) customer master table.

Each day a small share of customers moves city, changes segment or email, gets a name
correction (Type 1), is deleted, or comes back after a delete; new customers sign up.
Everything is driven by one seeded ``numpy`` generator, so a given seed always produces
identical snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_NAMES = ["Anna", "Lukas", "Mia", "Leon", "Emma", "Finn", "Sophie", "Jonas", "Lea",
               "Paul", "Hannah", "Elias", "Lina", "Noah", "Marie", "Ben", "Aylin", "Mehmet",
               "Priya", "Arjun", "Olga", "Piotr", "Sara", "Luca"]
LAST_NAMES = ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner",
              "Becker", "Schulz", "Hoffmann", "Koch", "Richter", "Klein", "Wolf", "Yilmaz",
              "Kaya", "Nowak", "Rossi", "Sharma", "Ivanova"]
CITIES = ["Frankfurt am Main", "Offenbach", "Darmstadt", "Wiesbaden", "Mainz", "Hanau",
          "Bad Homburg", "Berlin", "Hamburg", "München", "Köln", "Stuttgart", "Leipzig"]
SEGMENTS = ["consumer", "small_business", "corporate", "premium"]
DOMAINS = ["example.de", "mail.example.com", "web.example.org"]


@dataclass(frozen=True)
class ChangeRates:
    """Daily probabilities per active customer (and absolute daily sign-ups)."""

    move_city: float = 0.02
    change_segment: float = 0.01
    change_email: float = 0.005
    fix_name: float = 0.2      # share of *dirty* names that get corrected per day
    delete: float = 0.004
    reactivate: float = 0.1    # share of deleted customers that return per day
    new_per_day: int = 12


def _email(rng: np.random.Generator, first: str, last: str, n: int) -> str | None:
    if rng.random() < 0.03:
        return None
    domain = DOMAINS[rng.integers(len(DOMAINS))]
    return f"{first.lower()}.{last.lower()}{n}@{domain}"


def _new_customer(rng: np.random.Generator, n: int) -> dict:
    first = FIRST_NAMES[rng.integers(len(FIRST_NAMES))]
    last = LAST_NAMES[rng.integers(len(LAST_NAMES))]
    name = f"{first} {last}"
    if rng.random() < 0.08:  # dirty source data: wrong casing / stray whitespace
        name = f"  {name.lower()} "
    return {
        "customer_id": f"C{n:06d}",
        "name": name,
        "email": _email(rng, first, last, n),
        "city": CITIES[rng.integers(len(CITIES))],
        "segment": SEGMENTS[rng.choice(len(SEGMENTS), p=[0.6, 0.25, 0.1, 0.05])],
    }


def _other(rng: np.random.Generator, options: list[str], current: str | None) -> str:
    choices = [o for o in options if o != current]
    return choices[rng.integers(len(choices))]


def generate_snapshots(
    n_customers: int = 1000,
    n_days: int = 30,
    start: date = date(2026, 1, 1),
    seed: int = 42,
    rates: ChangeRates | None = None,
) -> list[tuple[date, pd.DataFrame]]:
    """Return ``n_days`` full snapshots as (snapshot_date, DataFrame) pairs."""
    rates = rates or ChangeRates()
    rng = np.random.default_rng(seed)
    active: dict[str, dict] = {}
    deleted: dict[str, dict] = {}
    next_id = 1
    for _ in range(n_customers):
        row = _new_customer(rng, next_id)
        active[row["customer_id"]] = row
        next_id += 1

    snapshots: list[tuple[date, pd.DataFrame]] = []
    for day_idx in range(n_days):
        day = start + timedelta(days=day_idx)
        if day_idx > 0:
            for cid in sorted(active):
                row = active[cid]
                if rng.random() < rates.move_city:
                    row["city"] = _other(rng, CITIES, row["city"])
                if rng.random() < rates.change_segment:
                    row["segment"] = _other(rng, SEGMENTS, row["segment"])
                if rng.random() < rates.change_email:
                    first, last = row["name"].strip().title().split(" ", 1)
                    row["email"] = _email(rng, first, last, int(cid[1:]) + day_idx)
                if row["name"] != row["name"].strip().title() and rng.random() < rates.fix_name:
                    row["name"] = row["name"].strip().title()
            for cid in sorted(deleted):
                if rng.random() < rates.reactivate:
                    active[cid] = deleted.pop(cid)
            for cid in sorted(active):
                if rng.random() < rates.delete:
                    deleted[cid] = active.pop(cid)
            for _ in range(rates.new_per_day):
                row = _new_customer(rng, next_id)
                active[row["customer_id"]] = row
                next_id += 1
        df = pd.DataFrame(sorted(active.values(), key=lambda r: r["customer_id"]))
        snapshots.append((day, df.astype("string")))
    return snapshots


def write_snapshots(snapshots: list[tuple[date, pd.DataFrame]], out_dir: Path) -> list[Path]:
    """Persist snapshots as ``customers_YYYY-MM-DD.csv`` (what an upstream export would be)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for day, df in snapshots:
        path = out_dir / f"customers_{day.isoformat()}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    return paths
