"""Deterministic synthetic POS export files with realistic defects.

Each store uploads one file per business day. The data is SYNTHETIC: store IDs,
SKUs and prices are invented, defects are injected at a known rate so the
validation layer has something to catch.
"""

from __future__ import annotations

import gzip
import io
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from s3etl.transform import REQUIRED_COLUMNS

STORES: dict[str, dict[str, str]] = {
    "ST001": {"currency": "EUR", "format": "csv"},
    "ST002": {"currency": "EUR", "format": "csv"},
    "ST003": {"currency": "EUR", "format": "csv.gz"},
    "ST004": {"currency": "CHF", "format": "csv"},
    "ST005": {"currency": "EUR", "format": "jsonl"},
    "ST006": {"currency": "GBP", "format": "jsonl.gz"},
}
SKUS = [f"SKU-{i:04d}" for i in range(1, 121)]
DEFECTS = ["blank_sku", "neg_qty", "bad_price", "bad_currency", "bad_ts", "duplicate"]


@dataclass(frozen=True)
class RawFile:
    key: str
    body: bytes


def _day_rows(rng: np.random.Generator, store: str, day: date, currency: str) -> pd.DataFrame:
    n_orders = int(rng.poisson(45))
    rows = []
    prices = {sku: round(float(rng.uniform(1.5, 80)), 2) for sku in SKUS}
    for o in range(1, n_orders + 1):
        order_id = f"{store}-{day:%Y%m%d}-{o:04d}"
        opened = datetime(day.year, day.month, day.day, 7) + timedelta(
            minutes=int(rng.integers(0, 14 * 60))
        )
        # ~3% of orders are late arrivals from the previous business day.
        if rng.random() < 0.03:
            opened -= timedelta(days=1)
            order_id = f"{store}-{day:%Y%m%d}-L{o:03d}"
        for line in range(1, int(rng.integers(1, 5)) + 1):
            sku = SKUS[int(rng.integers(0, len(SKUS)))]
            rows.append(
                {
                    "order_id": order_id,
                    "line_no": str(line),
                    "store_id": store,
                    "sku": sku,
                    "quantity": str(int(rng.integers(1, 6))),
                    "unit_price": f"{prices[sku]:.2f}",
                    "currency": currency,
                    "ordered_at": opened.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def _inject_defects(rng: np.random.Generator, df: pd.DataFrame, rate: float) -> pd.DataFrame:
    df = df.copy()
    n_bad = int(rng.binomial(len(df), rate))
    idx = rng.choice(len(df), size=n_bad, replace=False)
    extra = []
    for i in idx:
        kind = DEFECTS[int(rng.integers(0, len(DEFECTS)))]
        if kind == "blank_sku":
            df.loc[i, "sku"] = ""
        elif kind == "neg_qty":
            df.loc[i, "quantity"] = "-1"
        elif kind == "bad_price":
            df.loc[i, "unit_price"] = "12,99"  # German decimal comma from a misconfigured till
        elif kind == "bad_currency":
            df.loc[i, "currency"] = "XXX"
        elif kind == "bad_ts":
            df.loc[i, "ordered_at"] = "31/12/2026 25:61"
        else:
            extra.append(df.loc[i].copy())  # same order line exported twice
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    return df


def serialise(df: pd.DataFrame, fmt: str) -> bytes:
    """Serialise rows to the store's export format (csv, csv.gz, jsonl, jsonl.gz)."""
    if fmt.startswith("csv"):
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        data = buf.getvalue().encode("utf-8")
    else:
        data = "\n".join(json.dumps(r) for r in df.to_dict("records")).encode("utf-8")
    return gzip.compress(data, mtime=0) if fmt.endswith(".gz") else data


def generate_files(
    start: date = date(2026, 12, 1),
    n_days: int = 7,
    seed: int = 42,
    defect_rate: float = 0.03,
    prefix: str = "incoming/orders/",
) -> list[RawFile]:
    """Generate one file per store and day, plus two edge-case files.

    Edge cases: a manual upload whose key contains spaces (URL-encoding in events)
    and a file from a till with a renamed column (whole-file schema failure).
    """
    rng = np.random.default_rng(seed)
    files: list[RawFile] = []
    for d in range(n_days):
        day = start + timedelta(days=d)
        for store, meta in STORES.items():
            df = _inject_defects(rng, _day_rows(rng, store, day, meta["currency"]), defect_rate)
            key = f"{prefix}{day:%Y-%m-%d}/{store}_{day:%Y%m%d}.{meta['format']}"
            files.append(RawFile(key, serialise(df, meta["format"])))

    manual_day = start + timedelta(days=2)
    manual = _day_rows(rng, "ST007", manual_day, "EUR").head(20)
    files.append(
        RawFile(f"{prefix}{manual_day:%Y-%m-%d}/ST007 manual upload.csv", serialise(manual, "csv"))
    )

    drift_day = start + timedelta(days=n_days - 1)
    drift = _day_rows(rng, "ST008", drift_day, "EUR").rename(columns={"quantity": "qty"})
    drift_key = f"{prefix}{drift_day:%Y-%m-%d}/ST008_{drift_day:%Y%m%d}.csv"
    files.append(RawFile(drift_key, serialise(drift, "csv")))
    return files
