"""Contract tests: the producer's real output must satisfy the contract it declares."""

import pytest

from datacontracts.contracts import REGISTRY
from datacontracts.generator import DEFECT_KINDS, generate_orders
from datacontracts.migrations import upcast
from datacontracts.validation import validate_batch

PRODUCER_VERSION = "1.1.0"


@pytest.fixture(scope="module")
def clean_batch():
    return generate_orders(2_000, seed=7, defect_rate=0.0)


def test_registry_lists_versions_in_semver_order():
    assert REGISTRY.versions("order_event") == ["1.0.0", "1.1.0", "2.0.0"]
    assert REGISTRY.latest("order_event").version == "2.0.0"


def test_producer_output_conforms_to_declared_contract(clean_batch):
    model = REGISTRY.get("order_event", PRODUCER_VERSION).model
    report = validate_batch(clean_batch.records, model, unique_key="order_id")
    assert report.invalid == 0, report.dead_letters[:3]


def test_upcasted_producer_output_conforms_to_v2(clean_batch):
    model = REGISTRY.get("order_event", "2.0.0").model
    upcasted = [upcast(r, "order_event", PRODUCER_VERSION, "2.0.0") for r in clean_batch.records]
    report = validate_batch(upcasted, model)
    assert report.invalid == 0, report.dead_letters[:3]


def test_legacy_consumer_rejects_exactly_the_new_enum_value(clean_batch):
    """Static check says 1.0.0 -> 1.1.0 is not forward compatible because of 'refunded'."""
    legacy = REGISTRY.get("order_event", "1.0.0").model
    report = validate_batch(clean_batch.records, legacy)
    rejected_status = {clean_batch.records[d.index]["status"] for d in report.dead_letters}
    assert report.invalid > 0
    assert rejected_status == {"refunded"}


@pytest.mark.parametrize("kind", [k for k in DEFECT_KINDS if k != "duplicate_order_id"])
def test_each_record_level_defect_is_rejected(kind, monkeypatch):
    import random

    from datacontracts import generator

    monkeypatch.setattr(random.Random, "choice", lambda self, seq: kind)
    batch = generator.generate_orders(50, seed=1, defect_rate=1.0)
    model = REGISTRY.get("order_event", PRODUCER_VERSION).model
    report = validate_batch(batch.records, model)
    defective = {i for i, d in enumerate(batch.defects) if d is not None}
    assert defective  # index 0 is always clean, the rest carry the defect
    assert {d.index for d in report.dead_letters} == defective


def test_amount_must_match_line_items():
    model = REGISTRY.get("order_event", PRODUCER_VERSION).model
    record = generate_orders(1, seed=3).records[0]
    record["amount_eur"] += 0.5
    report = validate_batch([record], model)
    assert report.dead_letters[0].errors[0]["type"] == "value_error"


def test_extra_fields_are_ignored_by_consumers():
    model = REGISTRY.get("order_event", "1.0.0").model
    record = generate_orders(1, seed=3).records[0]
    record["status"] = "paid"
    record["some_future_field"] = 123
    assert validate_batch([record], model).invalid == 0
