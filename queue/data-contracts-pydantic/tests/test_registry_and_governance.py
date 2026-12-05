import shutil
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel

from datacontracts.contracts import REGISTRY
from datacontracts.governance import check_registry
from datacontracts.registry import ContractRegistry, bump_kind, parse_semver

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"


def test_parse_and_bump():
    assert parse_semver("1.10.2") == (1, 10, 2)
    assert bump_kind("1.0.0", "1.0.1") == "patch"
    assert bump_kind("1.0.3", "1.1.0") == "minor"
    assert bump_kind("1.9.0", "2.0.0") == "major"
    with pytest.raises(ValueError):
        bump_kind("2.0.0", "1.0.0")
    with pytest.raises(ValueError):
        parse_semver("v1")


def test_duplicate_registration_fails():
    reg = ContractRegistry()

    @reg.register("x", "1.0.0")
    class A(BaseModel):
        a: int

    with pytest.raises(ValueError):
        reg.register("x", "1.0.0")(A)


def test_committed_snapshots_match_code():
    """The real CI gate: the shipped registry passes against committed snapshots."""
    result = check_registry(REGISTRY, SCHEMA_DIR)
    assert result.ok, result.errors
    assert result.warnings == []


def _registry(new_status: tuple[str, ...], new_version: str) -> ContractRegistry:
    reg = ContractRegistry()

    @reg.register("evt", "1.0.0")
    class V1(BaseModel):
        status: Literal["a", "b"]

    status_type = Literal[new_status]  # type: ignore[valid-type]

    @reg.register("evt", new_version)
    class V2(BaseModel):
        status: status_type  # type: ignore[valid-type]

    return reg


def test_breaking_change_with_minor_bump_fails(tmp_path):
    reg = _registry(("a",), "1.1.0")  # removed enum value -> major required
    reg.export_snapshots(tmp_path)
    result = check_registry(reg, tmp_path)
    assert not result.ok
    assert "requires major" in result.errors[0]


def test_breaking_change_with_major_bump_passes(tmp_path):
    reg = _registry(("a",), "2.0.0")
    reg.export_snapshots(tmp_path)
    assert check_registry(reg, tmp_path).ok


def test_editing_a_published_contract_is_detected(tmp_path):
    shutil.copytree(SCHEMA_DIR, tmp_path / "schemas")
    path = tmp_path / "schemas" / "order_event" / "1.0.0.json"
    path.write_text(path.read_text().replace('"cancelled"', '"canceled"'))
    result = check_registry(REGISTRY, tmp_path / "schemas")
    assert any("modified in place" in e for e in result.errors)


def test_unpublished_version_is_a_warning(tmp_path):
    reg = _registry(("a", "b", "c"), "1.1.0")
    assert check_registry(reg, tmp_path).warnings
    written = reg.export_snapshots(tmp_path)
    assert len(written) == 2
    assert reg.export_snapshots(tmp_path) == []  # immutable: nothing rewritten
