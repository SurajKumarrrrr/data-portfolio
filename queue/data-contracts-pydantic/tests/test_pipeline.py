import json

import pytest

from datacontracts.__main__ import main
from datacontracts.generator import generate_orders
from datacontracts.migrations import upcast
from datacontracts.pipeline import run
from datacontracts.validation import validate_batch


def test_generator_is_deterministic():
    a = generate_orders(200, seed=11, defect_rate=0.2)
    b = generate_orders(200, seed=11, defect_rate=0.2)
    assert a == b
    assert a.defects[0] is None
    with pytest.raises(ValueError):
        generate_orders(1, defect_rate=1.5)


def test_upcast_converts_money_to_cents():
    record = {
        "order_id": "ORD-00000001",
        "amount_eur": 19.99,
        "items": [{"sku": "SKU-100", "quantity": 1, "unit_price": 19.99}],
    }
    out = upcast(record, "order_event", "1.0.0", "2.0.0")
    assert out["amount_cents"] == 1999
    assert out["currency"] == "EUR"
    assert out["items"][0]["unit_price_cents"] == 1999
    assert "amount_eur" not in out
    assert record["amount_eur"] == 19.99  # input not mutated


def test_upcast_rejects_downcast():
    with pytest.raises(ValueError):
        upcast({}, "order_event", "2.0.0", "1.0.0")


def test_unique_key_keeps_first_occurrence():
    from datacontracts.contracts import REGISTRY

    records = generate_orders(3, seed=5).records
    records[2]["order_id"] = records[1]["order_id"]
    model = REGISTRY.get("order_event", "1.1.0").model
    report = validate_batch(records, model, unique_key="order_id")
    assert report.valid_indices == [0, 1]
    assert report.dead_letters[0].errors[0]["type"] == "duplicate_key"


def test_run_end_to_end(tmp_path):
    result = run(n=1_000, seed=42, defect_rate=0.1, out_dir=tmp_path)
    det = result["defect_detection"]
    assert det["false_positives"] == 0
    assert det["recall"] >= 0.95
    assert result["finance_consumer_2_0_0"]["invalid"] == 0
    assert result["finance_consumer_2_0_0"]["reconciles"] is True
    assert set(result["legacy_consumer_1_0_0"]["rejected_by_status"]) <= {"refunded"}
    lines = (tmp_path / "accepted.jsonl").read_text().splitlines()
    assert len(lines) == result["gate"]["valid"]
    assert json.loads((tmp_path / "report.json").read_text())["config"]["n"] == 1_000


def test_cli_check_and_compat(capsys, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    assert main(["check"]) == 0
    assert "contract check passed" in capsys.readouterr().out
    assert main(["compat", "order_event", "1.0.0", "1.1.0"]) == 0
    assert json.loads(capsys.readouterr().out)["level"] == "BACKWARD"
