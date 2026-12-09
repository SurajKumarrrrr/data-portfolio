"""Deterministic synthetic OLTP workload against the source database.

Simulates a web shop: new customers, new orders, status transitions
(pending -> paid -> shipped -> delivered, or -> cancelled), customers moving city,
hard deletes of cancelled orders, and one online schema change halfway through.
All data is synthetic and generated from a fixed seed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg

SCHEMA_SQL = Path(__file__).resolve().parents[2] / "sql" / "source_schema.sql"
TABLES = ["shop.customers", "shop.orders"]

CITIES = ["Frankfurt", "Offenbach", "Darmstadt", "Wiesbaden", "Mainz", "Hanau", "Bad Homburg"]
FIRST = ["Anna", "Lukas", "Mia", "Leon", "Emma", "Noah", "Sofia", "Paul", "Lea", "Jonas"]
LAST = ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker"]
CHANNELS = ["web", "app", "marketplace"]
NEXT_STATUS = {"pending": "paid", "paid": "shipped", "shipped": "delivered"}
BASE_TIME = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


@dataclass
class WorkloadStats:
    transactions: int = 0
    inserts: int = 0
    updates: int = 0
    deletes: int = 0
    schema_changes: int = 0
    by_table: dict[str, int] = field(default_factory=dict)

    def count(self, table: str, op: str, n: int = 1) -> None:
        setattr(self, op, getattr(self, op) + n)
        self.by_table[table] = self.by_table.get(table, 0) + n


def reset_source_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_SQL.read_text(encoding="utf-8"))


def _long_note(rng: random.Random) -> str:
    # ~3 KB, stored out of line (STORAGE EXTERNAL) -> exercises unchanged-TOAST handling
    words = ["Bitte", "beim", "Nachbarn", "abgeben", "Geschenk", "verpacken", "danke"]
    return " ".join(rng.choice(words) for _ in range(450))


def run_workload(
    conn: psycopg.Connection,
    n_transactions: int,
    seed: int = 42,
    schema_change_at: float | None = 0.5,
) -> WorkloadStats:
    """Run ``n_transactions`` small OLTP transactions. Each is committed separately."""
    rng = random.Random(seed)
    stats = WorkloadStats()
    customers: list[int] = []
    open_orders: dict[int, str] = {}  # order_id -> status
    cancelled: list[int] = []
    has_channel = False
    change_at = int(n_transactions * schema_change_at) if schema_change_at is not None else -1

    for i in range(n_transactions):
        ts = BASE_TIME + timedelta(minutes=7 * i)
        with conn.transaction():
            if i == change_at:
                conn.execute("ALTER TABLE shop.orders ADD COLUMN sales_channel TEXT")
                has_channel = True
                stats.schema_changes += 1

            roll = rng.random()
            if not customers or roll < 0.08:
                cid = conn.execute(
                    "INSERT INTO shop.customers (full_name, city, is_business, created_at)"
                    " VALUES (%s, %s, %s, %s) RETURNING customer_id",
                    (
                        f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                        rng.choice(CITIES),
                        rng.random() < 0.15,
                        ts,
                    ),
                ).fetchone()[0]
                customers.append(cid)
                stats.count("customers", "inserts")
            elif roll < 0.10:
                conn.execute(
                    "UPDATE shop.customers SET city = %s WHERE customer_id = %s",
                    (rng.choice(CITIES), rng.choice(customers)),
                )
                stats.count("customers", "updates")
            elif roll < 0.42 or not open_orders:
                # a basket checkout: 1-3 orders in one transaction
                for _ in range(rng.choice([1, 1, 1, 2, 3])):
                    cols = "customer_id, status, amount_eur, notes, created_at, updated_at"
                    vals: list = [
                        rng.choice(customers),
                        "pending",
                        round(rng.lognormvariate(3.6, 0.7), 2),
                        _long_note(rng) if rng.random() < 0.08 else None,
                        ts,
                        ts,
                    ]
                    if has_channel:
                        cols += ", sales_channel"
                        vals.append(rng.choices(CHANNELS, weights=[5, 4, 1])[0])
                    oid = conn.execute(
                        f"INSERT INTO shop.orders ({cols}) VALUES"
                        f" ({', '.join(['%s'] * len(vals))}) RETURNING order_id",
                        vals,
                    ).fetchone()[0]
                    open_orders[oid] = "pending"
                    stats.count("orders", "inserts")
            elif roll < 0.94:
                oid = rng.choice(sorted(open_orders))
                status = open_orders[oid]
                new = "cancelled" if status == "pending" and rng.random() < 0.12 else NEXT_STATUS[
                    status
                ]
                conn.execute(
                    "UPDATE shop.orders SET status = %s, updated_at = %s WHERE order_id = %s",
                    (new, ts, oid),
                )
                stats.count("orders", "updates")
                if new in ("delivered", "cancelled"):
                    del open_orders[oid]
                    if new == "cancelled":
                        cancelled.append(oid)
                else:
                    open_orders[oid] = new
            elif cancelled:
                conn.execute("DELETE FROM shop.orders WHERE order_id = %s", (cancelled.pop(0),))
                stats.count("orders", "deletes")
            else:
                conn.execute(
                    "UPDATE shop.orders SET amount_eur = amount_eur * 0.9, updated_at = %s"
                    " WHERE order_id = %s",
                    (ts, rng.choice(sorted(open_orders))),
                )
                stats.count("orders", "updates")
        stats.transactions += 1
    return stats
