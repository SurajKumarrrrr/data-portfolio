"""The ``order_event`` contract between the checkout service (producer) and its consumers.

Version history
---------------
1.0.0  initial contract
1.1.0  adds optional ``channel`` and the status ``refunded`` (backward compatible)
2.0.0  money as integer minor units + explicit ``currency``; ``amount_eur`` removed (breaking)
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from datacontracts.contracts import REGISTRY

ORDER_ID_PATTERN = r"^ORD-\d{8}$"
CUSTOMER_ID_PATTERN = r"^CUST-\d{5}$"
SKU_PATTERN = r"^SKU-\d{3}$"


class _Contract(BaseModel):
    # Consumers ignore unknown fields, so adding optional fields never breaks old readers.
    model_config = ConfigDict(extra="ignore", frozen=True)


class LineItemV1(_Contract):
    sku: str = Field(pattern=SKU_PATTERN)
    quantity: int = Field(ge=1, le=100)
    unit_price: float = Field(ge=0, le=10_000)


class LineItemV2(_Contract):
    sku: str = Field(pattern=SKU_PATTERN)
    quantity: int = Field(ge=1, le=100)
    unit_price_cents: int = Field(ge=0, le=1_000_000)


def _check_total(total: float, items_total: float, tolerance: float) -> None:
    if abs(total - items_total) > tolerance:
        raise ValueError(f"order total {total} does not match sum of line items {items_total}")


@REGISTRY.register("order_event", "1.0.0")
class OrderEventV1_0(_Contract):
    """Order lifecycle event as emitted by the checkout service."""

    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    customer_id: str = Field(pattern=CUSTOMER_ID_PATTERN)
    order_ts: datetime
    status: Literal["created", "paid", "shipped", "cancelled"]
    items: list[LineItemV1] = Field(min_length=1, max_length=50)
    amount_eur: float = Field(gt=0, le=100_000)

    @model_validator(mode="after")
    def total_matches_items(self) -> OrderEventV1_0:
        _check_total(self.amount_eur, sum(i.quantity * i.unit_price for i in self.items), 0.01)
        return self


@REGISTRY.register("order_event", "1.1.0")
class OrderEventV1_1(_Contract):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    customer_id: str = Field(pattern=CUSTOMER_ID_PATTERN)
    order_ts: datetime
    status: Literal["created", "paid", "shipped", "cancelled", "refunded"]
    items: list[LineItemV1] = Field(min_length=1, max_length=50)
    amount_eur: float = Field(gt=0, le=100_000)
    channel: Literal["web", "app", "store"] | None = None

    @model_validator(mode="after")
    def total_matches_items(self) -> OrderEventV1_1:
        _check_total(self.amount_eur, sum(i.quantity * i.unit_price for i in self.items), 0.01)
        return self


@REGISTRY.register("order_event", "2.0.0")
class OrderEventV2_0(_Contract):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    customer_id: str = Field(pattern=CUSTOMER_ID_PATTERN)
    order_ts: datetime
    status: Literal["created", "paid", "shipped", "cancelled", "refunded"]
    items: list[LineItemV2] = Field(min_length=1, max_length=50)
    amount_cents: int = Field(gt=0, le=10_000_000)
    currency: Literal["EUR", "USD", "GBP"]
    channel: Literal["web", "app", "store"] | None = None

    @model_validator(mode="after")
    def total_matches_items(self) -> OrderEventV2_0:
        _check_total(self.amount_cents, sum(i.quantity * i.unit_price_cents for i in self.items), 0)
        return self
