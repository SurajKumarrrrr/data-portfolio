"""Deterministic generator for daily batches of raw order events (JSON Lines).

The data is synthetic. It imitates what a webshop's order service might drop into a
landing zone once per day, including the usual mess:

* status updates for orders created on earlier days (upsert candidates),
* exact duplicate lines (at-least-once delivery),
* late events that are *older* than what the lakehouse already has,
* invalid records (missing customer, negative quantity, unknown status),
* a few lines that are not valid JSON at all,
* a schema change: from ``schema_change_day`` on, events carry
  ``coupon_code`` and ``discount_pct``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

CATEGORIES = ("electronics", "books", "fashion", "home", "sports", "toys")
COUNTRIES = ("DE", "DE", "DE", "AT", "CH", "NL", "FR")  # DE weighted on purpose
PRICE_RANGE = {
    "electronics": (49.0, 899.0),
    "books": (7.0, 45.0),
    "fashion": (15.0, 180.0),
    "home": (12.0, 350.0),
    "sports": (10.0, 250.0),
    "toys": (8.0, 120.0),
}
COUPONS = ("WINTER10", "WELCOME15", "BLACKFRIDAY25")
COUPON_PCT = {"WINTER10": 0.10, "WELCOME15": 0.15, "BLACKFRIDAY25": 0.25}

START_DATE = date(2026, 11, 1)


@dataclass
class GeneratorConfig:
    seed: int = 42
    days: int = 7
    new_orders_per_day: int = 400
    n_customers: int = 900
    update_share: float = 0.35  # share of open orders that receive a status update per day
    duplicate_rate: float = 0.02
    invalid_rate: float = 0.015
    malformed_rate: float = 0.004
    late_event_rate: float = 0.01
    schema_change_day: int = 5  # 1-based day on which coupon fields appear
    start_date: date = START_DATE


@dataclass
class _Order:
    order_id: str
    customer_id: str
    category: str
    country: str
    quantity: int
    unit_price: float
    order_ts: datetime
    status: str
    event_ts: datetime
    coupon_code: str | None = None
    history: list[dict] = field(default_factory=list)


def _iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _event(order: _Order, with_coupons: bool) -> dict:
    payload = {
        "order_id": order.order_id,
        "customer_id": order.customer_id,
        "category": order.category,
        "country": order.country,
        "quantity": order.quantity,
        "unit_price": order.unit_price,
        "status": order.status,
        "order_ts": _iso(order.order_ts),
        "event_ts": _iso(order.event_ts),
    }
    if with_coupons:
        payload["coupon_code"] = order.coupon_code
        payload["discount_pct"] = COUPON_PCT.get(order.coupon_code or "", 0.0)
    return payload


def _next_status(status: str, rng: random.Random) -> str | None:
    transitions = {
        "created": [("paid", 0.8), ("cancelled", 0.2)],
        "paid": [("shipped", 0.9), ("cancelled", 0.1)],
        "shipped": [("returned", 0.12), (None, 0.88)],
    }
    options = transitions.get(status)
    if not options:
        return None
    r, acc = rng.random(), 0.0
    for nxt, p in options:
        acc += p
        if r < acc:
            return nxt
    return None


def _corrupt(event: dict, rng: random.Random) -> dict:
    bad = dict(event)
    kind = rng.choice(("missing_customer", "negative_quantity", "unknown_status", "bad_price"))
    if kind == "missing_customer":
        bad["customer_id"] = None
    elif kind == "negative_quantity":
        bad["quantity"] = -abs(bad["quantity"])
    elif kind == "unknown_status":
        bad["status"] = "lost_in_space"
    else:
        bad["unit_price"] = "n/a"
    return bad


def generate_batches(cfg: GeneratorConfig) -> dict[date, list[str]]:
    """Return ``{batch_date: [json lines]}`` for ``cfg.days`` consecutive days."""
    rng = random.Random(cfg.seed)
    open_orders: list[_Order] = []
    batches: dict[date, list[str]] = {}
    order_seq = 0

    for day_idx in range(cfg.days):
        day = cfg.start_date + timedelta(days=day_idx)
        day_start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        with_coupons = day_idx + 1 >= cfg.schema_change_day
        events: list[dict] = []

        # 1) status updates for orders from earlier days
        for order in list(open_orders):
            if rng.random() > cfg.update_share:
                continue
            nxt = _next_status(order.status, rng)
            if nxt is None:
                open_orders.remove(order)
                continue
            order.history.append(_event(order, with_coupons))
            order.status = nxt
            order.event_ts = day_start + timedelta(seconds=rng.randint(0, 86_399))
            events.append(_event(order, with_coupons))
            if nxt in ("cancelled", "returned"):
                open_orders.remove(order)

        # 2) brand-new orders
        for _ in range(cfg.new_orders_per_day):
            order_seq += 1
            category = rng.choice(CATEGORIES)
            lo, hi = PRICE_RANGE[category]
            ts = day_start + timedelta(seconds=rng.randint(0, 86_399))
            order = _Order(
                order_id=f"O{order_seq:06d}",
                customer_id=f"C{rng.randint(1, cfg.n_customers):05d}",
                category=category,
                country=rng.choice(COUNTRIES),
                quantity=rng.choices((1, 2, 3, 4), weights=(70, 20, 7, 3))[0],
                unit_price=round(rng.uniform(lo, hi), 2),
                order_ts=ts,
                status="created",
                event_ts=ts,
                coupon_code=(
                    rng.choice(COUPONS) if with_coupons and rng.random() < 0.3 else None
                ),
            )
            open_orders.append(order)
            events.append(_event(order, with_coupons))

        # 3) late events: re-send an *older* state of some order (must be ignored downstream)
        with_history = [o for o in open_orders if o.history]
        n_late = int(len(events) * cfg.late_event_rate)
        for order in rng.sample(with_history, min(n_late, len(with_history))):
            events.append(order.history[0])

        # 4) invalid records and duplicates
        n_invalid = int(len(events) * cfg.invalid_rate)
        for idx in rng.sample(range(len(events)), n_invalid):
            events[idx] = _corrupt(events[idx], rng)
        n_dupes = int(len(events) * cfg.duplicate_rate)
        events.extend(rng.sample(events, n_dupes))
        rng.shuffle(events)

        lines = [json.dumps(e, sort_keys=True) for e in events]
        n_malformed = int(len(lines) * cfg.malformed_rate)
        for idx in rng.sample(range(len(lines)), n_malformed):
            lines[idx] = lines[idx][: len(lines[idx]) // 2]  # truncated write
        batches[day] = lines

    return batches


def write_batches(batches: dict[date, list[str]], landing_dir: Path) -> list[Path]:
    """Write each batch to ``landing_dir/orders_<YYYY-MM-DD>.jsonl`` and return the paths."""
    landing_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for day, lines in sorted(batches.items()):
        path = landing_dir / f"orders_{day.isoformat()}.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)
    return paths
