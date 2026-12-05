"""End-to-end demo: producer -> contract gate -> two consumers on different versions."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datacontracts.compatibility import compare_schemas
from datacontracts.contracts import REGISTRY
from datacontracts.generator import DEFECT_KINDS, generate_orders
from datacontracts.migrations import upcast
from datacontracts.validation import validate_batch

CONTRACT = "order_event"
PRODUCER_VERSION = "1.1.0"
LEGACY_CONSUMER_VERSION = "1.0.0"
FINANCE_CONSUMER_VERSION = "2.0.0"


def compatibility_matrix() -> list[dict[str, Any]]:
    """Compatibility level for every ordered pair of versions (old -> new)."""
    versions = REGISTRY.versions(CONTRACT)
    rows = []
    for i, old in enumerate(versions):
        for new in versions[i + 1 :]:
            report = compare_schemas(
                REGISTRY.get(CONTRACT, old).json_schema(), REGISTRY.get(CONTRACT, new).json_schema()
            )
            rows.append(
                {
                    "old": old,
                    "new": new,
                    "level": report.level,
                    "required_bump": report.required_bump,
                    "changes": len(report.changes),
                    "breaking_for_new_readers": sum(not c.backward for c in report.changes),
                    "breaking_for_old_readers": sum(not c.forward for c in report.changes),
                }
            )
    return rows


def defect_detection(defects: list[str | None], rejected: set[int]) -> dict[str, Any]:
    injected = Counter(d for d in defects if d is not None)
    caught = Counter(d for i, d in enumerate(defects) if d is not None and i in rejected)
    false_positives = sum(1 for i in rejected if defects[i] is None)
    per_kind = {
        kind: {"injected": injected[kind], "caught": caught[kind]}
        for kind in DEFECT_KINDS
        if injected[kind]
    }
    total = sum(injected.values())
    return {
        "injected": total,
        "caught": sum(caught.values()),
        "recall": round(sum(caught.values()) / total, 4) if total else 1.0,
        "false_positives": false_positives,
        "per_kind": per_kind,
    }


def run(n: int, seed: int, defect_rate: float, out_dir: Path | None = None) -> dict[str, Any]:
    batch = generate_orders(n, seed=seed, defect_rate=defect_rate)
    producer_model = REGISTRY.get(CONTRACT, PRODUCER_VERSION).model

    # 1) Contract gate at the producer boundary, record rules + batch-level uniqueness.
    started = time.perf_counter()
    gate = validate_batch(
        batch.records, producer_model, f"{CONTRACT}@{PRODUCER_VERSION}", unique_key="order_id"
    )
    elapsed = time.perf_counter() - started
    rejected = {d.index for d in gate.dead_letters}
    record_only = validate_batch(batch.records, producer_model)
    record_rejected = {d.index for d in record_only.dead_letters}

    accepted = [batch.records[i] for i in gate.valid_indices]

    # 2) Legacy consumer still pinned to 1.0.0 reads 1.1.0 data (forward-compat in practice).
    legacy_model = REGISTRY.get(CONTRACT, LEGACY_CONSUMER_VERSION).model
    legacy = validate_batch(accepted, legacy_model, f"{CONTRACT}@{LEGACY_CONSUMER_VERSION}")
    legacy_reject_status = Counter(accepted[d.index]["status"] for d in legacy.dead_letters)

    # 3) Finance consumer on 2.0.0 reads the same data through the upcaster chain.
    finance_model = REGISTRY.get(CONTRACT, FINANCE_CONSUMER_VERSION).model
    upcasted = [upcast(r, CONTRACT, PRODUCER_VERSION, FINANCE_CONSUMER_VERSION) for r in accepted]
    finance = validate_batch(upcasted, finance_model, f"{CONTRACT}@{FINANCE_CONSUMER_VERSION}")
    eur_total = round(sum(r["amount_eur"] for r in accepted), 2)
    cents_total = sum(o.amount_cents for o in finance.valid)

    result = {
        "config": {"n": n, "seed": seed, "defect_rate": defect_rate},
        "gate": gate.summary(),
        "gate_throughput_records_per_s": round(n / elapsed) if elapsed else None,
        "defect_detection": defect_detection(batch.defects, rejected),
        "defect_detection_record_rules_only": defect_detection(batch.defects, record_rejected),
        "legacy_consumer_1_0_0": {
            **legacy.summary(),
            "rejected_by_status": dict(legacy_reject_status),
        },
        "finance_consumer_2_0_0": {
            **finance.summary(),
            "revenue_eur_v1_1": eur_total,
            "revenue_eur_v2_0": cents_total / 100,
            "reconciles": round(eur_total * 100) == cents_total,
        },
        "compatibility_matrix": compatibility_matrix(),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "accepted.jsonl").open("w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in accepted)
        with (out_dir / "dead_letter.jsonl").open("w") as fh:
            fh.writelines(json.dumps(d.to_dict()) + "\n" for d in gate.dead_letters)
        (out_dir / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
