"""Deterministic simulator of three operational source systems (synthetic data).

Every simulated day produces one extract per source:
* ``crm_customers`` (CRM): full extract on day 0, then deltas with new customers, changed
  attributes (moves, segment upgrades, new e-mail), unchanged re-sends, an exact duplicate
  row and messy key formatting (``" c0042"``) - the kind of noise a vault must absorb.
* ``catalog_products`` (PIM): full extract on day 0, then price changes and new products.
* ``shop_orders`` (SHOP): new orders (one row per order line) plus re-sent orders whose
  status moved on (placed -> shipped -> delivered, or cancelled). About 4 % are guest
  checkouts without a customer id.

All randomness comes from one seeded ``random.Random``, so a seed always yields the
same batches. The data is synthetic and only meant to exercise the loading logic.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

CITIES = ["Frankfurt", "Offenbach", "Darmstadt", "Wiesbaden", "Mainz", "Hanau", "Bad Homburg"]
SEGMENTS = ["consumer", "small_business", "corporate"]
CHANNELS = ["web", "app", "marketplace"]
FIRST = ["Anna", "Lukas", "Mia", "Leon", "Emma", "Finn", "Lea", "Jonas", "Sofia", "Paul", "Priya"]
LAST = ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker", "Rao"]
CATEGORIES = {
    "coffee": (6.0, 25.0),
    "tea": (3.0, 15.0),
    "kitchen": (10.0, 120.0),
    "snacks": (1.5, 8.0),
}


@dataclass
class Batch:
    """One day of extracts from all source systems."""

    load_dts: datetime
    crm_customers: pd.DataFrame
    catalog_products: pd.DataFrame
    shop_orders: pd.DataFrame

    def extracts(self) -> dict[str, pd.DataFrame]:
        # Order matters only for readability; the vault is insensitive to it.
        return {
            "crm_customers": self.crm_customers,
            "catalog_products": self.catalog_products,
            "shop_orders": self.shop_orders,
        }


class SourceSimulator:
    """Stateful simulator: call :meth:`batches` once to get ``days`` daily extracts."""

    def __init__(
        self,
        seed: int = 42,
        n_customers: int = 200,
        n_products: int = 40,
        orders_per_day: int = 60,
        start: date = date(2026, 1, 5),
    ) -> None:
        self.rng = random.Random(seed)
        self.n_customers = n_customers
        self.n_products = n_products
        self.orders_per_day = orders_per_day
        self.start = start
        self.customers: dict[str, dict] = {}
        self.products: dict[str, dict] = {}
        self.orders: dict[str, dict] = {}
        self._next_customer = 1
        self._next_product = 1
        self._next_order = 1

    # ------------------------------------------------------------------ entities
    def _new_customer(self) -> dict:
        cid = f"C{self._next_customer:04d}"
        self._next_customer += 1
        first, last = self.rng.choice(FIRST), self.rng.choice(LAST)
        customer = {
            "customer_id": cid,
            "full_name": f"{first} {last}",
            "email": f"{first.lower()}.{cid.lower()}@example.de",
            "city": self.rng.choice(CITIES),
            "segment": self.rng.choices(SEGMENTS, weights=[70, 20, 10])[0],
        }
        self.customers[cid] = customer
        return customer

    def _new_product(self) -> dict:
        code = f"P{self._next_product:03d}"
        self._next_product += 1
        category = self.rng.choice(list(CATEGORIES))
        low, high = CATEGORIES[category]
        product = {
            "product_code": code,
            "product_name": f"{category.title()} item {code}",
            "category": category,
            "list_price": round(self.rng.uniform(low, high), 2),
        }
        self.products[code] = product
        return product

    def _messy(self, key: str) -> str:
        """Simulate inconsistent key formatting in source systems (10 % of rows)."""
        return f" {key.lower()} " if self.rng.random() < 0.10 else key

    # ------------------------------------------------------------------ extracts
    def _crm_extract(self, day: int) -> pd.DataFrame:
        if day == 0:
            rows = [dict(self._new_customer()) for _ in range(self.n_customers)]
        else:
            existing = list(self.customers.values())
            rows = []
            for customer in self.rng.sample(existing, k=max(1, len(existing) * 3 // 100)):
                field_ = self.rng.choice(["city", "segment", "email"])
                if field_ == "city":
                    customer["city"] = self.rng.choice(
                        [c for c in CITIES if c != customer["city"]]
                    )
                elif field_ == "segment":
                    customer["segment"] = self.rng.choice(
                        [s for s in SEGMENTS if s != customer["segment"]]
                    )
                else:
                    customer["email"] = customer["email"].replace("example.de", "mail.example")
                rows.append(dict(customer))
            resends = self.rng.sample(existing, k=max(1, len(existing) * 2 // 100))
            rows += [dict(c) for c in resends]
            rows += [dict(self._new_customer()) for _ in range(self.rng.randint(3, 7))]
            rows.append(dict(rows[0]))  # exact duplicate row within the extract
        for row in rows:
            row["customer_id"] = self._messy(row["customer_id"])
        return pd.DataFrame(rows)

    def _catalog_extract(self, day: int) -> pd.DataFrame:
        if day == 0:
            rows = [dict(self._new_product()) for _ in range(self.n_products)]
        else:
            rows = []
            for product in self.rng.sample(list(self.products.values()), k=self.rng.randint(1, 3)):
                factor = self.rng.uniform(0.9, 1.15)
                product["list_price"] = round(product["list_price"] * factor, 2)
                rows.append(dict(product))
            if self.rng.random() < 0.3:
                rows.append(dict(self._new_product()))
        return pd.DataFrame(rows)

    def _advance_statuses(self) -> list[str]:
        changed = []
        for order_id, order in self.orders.items():
            status, r = order["status"], self.rng.random()
            if status == "placed" and r < 0.05:
                order["status"] = "cancelled"
            elif status == "placed" and r < 0.75:
                order["status"] = "shipped"
            elif status == "shipped" and r < 0.5:
                order["status"] = "delivered"
            else:
                continue
            changed.append(order_id)
        return changed

    def _orders_extract(self, day: int, day_start: datetime) -> pd.DataFrame:
        changed = self._advance_statuses() if day > 0 else []
        new_ids = []
        customer_ids = list(self.customers)
        product_codes = list(self.products)
        n_orders = self.rng.randint(int(self.orders_per_day * 0.8), int(self.orders_per_day * 1.2))
        for _ in range(n_orders):
            order_id = f"O{self._next_order:06d}"
            self._next_order += 1
            guest = self.rng.random() < 0.04
            lines = [
                {
                    "product_code": code,
                    "quantity": self.rng.randint(1, 5),
                    "unit_price": self.products[code]["list_price"],
                }
                for code in self.rng.sample(product_codes, k=self.rng.randint(1, 4))
            ]
            self.orders[order_id] = {
                "order_id": order_id,
                "customer_id": None if guest else self.rng.choice(customer_ids),
                "order_ts": day_start + timedelta(seconds=self.rng.randint(0, 86_399)),
                "status": "placed",
                "channel": self.rng.choice(CHANNELS),
                "lines": lines,
            }
            new_ids.append(order_id)
        rows = []
        for order_id in changed + new_ids:
            order = self.orders[order_id]
            header = {k: v for k, v in order.items() if k != "lines"}
            if header["customer_id"] is not None:
                header["customer_id"] = self._messy(header["customer_id"])
            rows += [{**header, **line} for line in order["lines"]]
        return pd.DataFrame(rows)

    def batches(self, days: int) -> list[Batch]:
        """Generate ``days`` consecutive daily batches (load_dts = midnight of each day)."""
        out = []
        for day in range(days):
            day_start = datetime.combine(self.start + timedelta(days=day), datetime.min.time())
            crm = self._crm_extract(day)
            catalog = self._catalog_extract(day)
            orders = self._orders_extract(day, day_start)
            out.append(Batch(day_start, crm, catalog, orders))
        return out
