"""Tiny helpers to read the Terraform code as data (via python-hcl2) for policy tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import hcl2

TF_DIR = Path(__file__).resolve().parents[1] / "terraform"


def attr(body: dict, key: str, default: Any = None) -> Any:
    """python-hcl2 wraps attribute values in a one-element list; unwrap it."""
    value = body.get(key, default)
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def load_all() -> dict[Path, dict]:
    return {p: hcl2.load(p.open(encoding="utf-8")) for p in sorted(TF_DIR.rglob("*.tf"))}


def blocks(kind: str) -> Iterator[tuple[Path, str, str, dict]]:
    """Yield (file, type, name, body) for every `resource` or `data` block."""
    for path, doc in load_all().items():
        for entry in doc.get(kind, []):
            for type_, named in entry.items():
                for name, body in named.items():
                    yield path, type_, name, body


def resources(type_: str) -> list[dict]:
    return [body for _, t, _, body in blocks("resource") if t == type_]


def named_blocks(kind: str) -> Iterator[tuple[Path, str, dict]]:
    """Yield (file, name, body) for every `variable` or `output` block."""
    for path, doc in load_all().items():
        for entry in doc.get(kind, []):
            for name, body in entry.items():
                yield path, name, body
