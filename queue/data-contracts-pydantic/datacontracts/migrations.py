"""Upcasters: pure functions that lift a record from one contract version to the next.

A consumer pinned to the newest major version can still read historical data by chaining
upcasters, e.g. ``1.0.0 -> 1.1.0 -> 2.0.0``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from datacontracts.contracts import REGISTRY
from datacontracts.registry import parse_semver

Record = dict[str, Any]
Upcaster = Callable[[Record], Record]

_UPCASTERS: dict[tuple[str, str, str], Upcaster] = {}


def upcaster(name: str, from_version: str, to_version: str) -> Callable[[Upcaster], Upcaster]:
    def decorator(fn: Upcaster) -> Upcaster:
        _UPCASTERS[(name, from_version, to_version)] = fn
        return fn

    return decorator


def _to_cents(value: Any) -> Any:
    """Convert a euro amount to integer cents; leave unparseable values for the contract."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    return round(value * 100)


@upcaster("order_event", "1.0.0", "1.1.0")
def _order_1_0_to_1_1(record: Record) -> Record:
    return record  # only additive, optional changes


@upcaster("order_event", "1.1.0", "2.0.0")
def _order_1_1_to_2_0(record: Record) -> Record:
    out = {k: v for k, v in record.items() if k != "amount_eur"}
    out["amount_cents"] = _to_cents(record.get("amount_eur"))
    out["currency"] = "EUR"  # v1 was EUR-only by definition
    out["items"] = [
        {
            "sku": it.get("sku"),
            "quantity": it.get("quantity"),
            "unit_price_cents": _to_cents(it.get("unit_price")),
        }
        for it in record.get("items", [])
    ]
    return out


def upcast(record: Record, name: str, from_version: str, to_version: str) -> Record:
    """Apply every upcaster between two registered versions, in order."""
    versions = REGISTRY.versions(name)
    if parse_semver(to_version) < parse_semver(from_version):
        raise ValueError("downcasting is not supported")
    start, end = versions.index(from_version), versions.index(to_version)
    result = copy.deepcopy(record)
    for a, b in zip(versions[start:end], versions[start + 1 : end + 1], strict=True):
        try:
            fn = _UPCASTERS[(name, a, b)]
        except KeyError as exc:
            raise LookupError(f"no upcaster for {name} {a} -> {b}") from exc
        result = fn(result)
    return result
