"""Deterministic synthetic producer for ``order_event@1.1.0`` with labelled defects.

The generator emits plain JSON-like dicts, exactly what a producer would put on a topic or
write to a landing zone. A configurable share of records gets exactly one injected defect,
and the defect label is returned so we can measure how many the contract catches.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

DEFECT_KINDS: tuple[str, ...] = (
    "missing_customer_id",
    "negative_quantity",
    "unknown_status",
    "amount_mismatch",
    "malformed_order_id",
    "bad_timestamp",
    "empty_items",
    "german_decimal_comma",
    "duplicate_order_id",
)

_STATUSES = ("created", "paid", "shipped", "cancelled", "refunded")
_STATUS_WEIGHTS = (0.15, 0.40, 0.30, 0.10, 0.05)
_CHANNELS = ("web", "app", "store", None)
_CHANNEL_WEIGHTS = (0.50, 0.30, 0.15, 0.05)
_START = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class GeneratedBatch:
    records: list[dict[str, Any]]
    defects: list[str | None]  # defect label per record, None = clean


def _clean_record(i: int, rng: random.Random) -> dict[str, Any]:
    items = [
        {
            "sku": f"SKU-{rng.randint(100, 999)}",
            "quantity": rng.randint(1, 5),
            "unit_price": round(rng.uniform(2.0, 250.0), 2),
        }
        for _ in range(rng.randint(1, 4))
    ]
    amount = round(sum(it["quantity"] * it["unit_price"] for it in items), 2)
    ts = _START + timedelta(seconds=rng.randint(0, 180 * 24 * 3600))
    record: dict[str, Any] = {
        "order_id": f"ORD-{i:08d}",
        "customer_id": f"CUST-{rng.randint(1, 2000):05d}",
        "order_ts": ts.isoformat().replace("+00:00", "Z"),
        "status": rng.choices(_STATUSES, _STATUS_WEIGHTS)[0],
        "items": items,
        "amount_eur": amount,
    }
    channel = rng.choices(_CHANNELS, _CHANNEL_WEIGHTS)[0]
    if channel is not None:
        record["channel"] = channel
    return record


def _inject(record: dict[str, Any], kind: str, i: int) -> None:
    if kind == "missing_customer_id":
        del record["customer_id"]
    elif kind == "negative_quantity":
        record["items"][0]["quantity"] = -1
    elif kind == "unknown_status":
        record["status"] = "lost_in_transit"
    elif kind == "amount_mismatch":
        record["amount_eur"] = round(record["amount_eur"] + 10.0, 2)
    elif kind == "malformed_order_id":
        record["order_id"] = f"ORD-{i:06d}AB"
    elif kind == "bad_timestamp":
        record["order_ts"] = "gestern 14:30"
    elif kind == "empty_items":
        record["items"] = []
        record["amount_eur"] = 0.0
    elif kind == "german_decimal_comma":
        record["amount_eur"] = f"{record['amount_eur']:.2f}".replace(".", ",")
    elif kind == "duplicate_order_id":
        record["order_id"] = f"ORD-{max(i - 1, 0):08d}"
    else:
        raise ValueError(f"unknown defect kind: {kind}")


def generate_orders(n: int, seed: int = 42, defect_rate: float = 0.0) -> GeneratedBatch:
    """Generate ``n`` order events; roughly ``defect_rate`` of them carry one defect."""
    if not 0.0 <= defect_rate <= 1.0:
        raise ValueError("defect_rate must be in [0, 1]")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    defects: list[str | None] = []
    for i in range(n):
        record = _clean_record(i, rng)
        kind: str | None = None
        if i > 0 and rng.random() < defect_rate:
            kind = rng.choice(DEFECT_KINDS)
            _inject(record, kind, i)
        records.append(record)
        defects.append(kind)
    return GeneratedBatch(records, defects)
