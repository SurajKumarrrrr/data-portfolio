"""Paths and constants shared by all layers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LakePaths:
    """Locations of the landing zone and every Delta table, relative to one base directory."""

    base: Path

    @property
    def landing(self) -> Path:
        return self.base / "landing"

    @property
    def bronze_orders(self) -> Path:
        return self.base / "bronze" / "orders_raw"

    @property
    def silver_orders(self) -> Path:
        return self.base / "silver" / "orders"

    @property
    def silver_quarantine(self) -> Path:
        return self.base / "silver" / "orders_quarantine"

    @property
    def gold_daily_revenue(self) -> Path:
        return self.base / "gold" / "daily_revenue"

    @property
    def gold_customer_summary(self) -> Path:
        return self.base / "gold" / "customer_summary"

    def ensure(self) -> None:
        self.landing.mkdir(parents=True, exist_ok=True)


VALID_STATUSES = ("created", "paid", "shipped", "cancelled", "returned")
NON_REVENUE_STATUSES = ("cancelled", "returned")


def read_df(table_path: Path, version: int | None = None, columns: list[str] | None = None):
    """Read a Delta table (optionally an older version) into pandas via Arrow."""
    from deltalake import DeltaTable

    dataset = DeltaTable(table_path, version=version).to_pyarrow_dataset()
    return dataset.to_table(columns=columns).to_pandas()
