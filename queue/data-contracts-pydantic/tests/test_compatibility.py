from typing import Literal

import pytest
from pydantic import BaseModel, Field

from datacontracts.compatibility import compare_schemas


def _schema(model: type[BaseModel]) -> dict:
    return model.model_json_schema()


def _kinds(report) -> set[str]:
    return {c.kind for c in report.changes}


class Base(BaseModel):
    id: int
    name: str


def test_identical_schemas_are_fully_compatible():
    report = compare_schemas(_schema(Base), _schema(Base))
    assert report.changes == []
    assert report.level == "FULL"
    assert report.required_bump == "patch"


def test_adding_optional_field_is_full_compatible_minor():
    class New(BaseModel):
        id: int
        name: str
        email: str | None = None

    report = compare_schemas(_schema(Base), _schema(New))
    assert report.level == "FULL"
    assert report.required_bump == "minor"


def test_adding_required_field_breaks_backward():
    class New(BaseModel):
        id: int
        name: str
        email: str

    report = compare_schemas(_schema(Base), _schema(New))
    assert report.level == "FORWARD"
    assert report.required_bump == "major"
    assert report.changes[0].path == "$.email"


def test_removing_required_field_breaks_forward_only():
    class New(BaseModel):
        id: int

    report = compare_schemas(_schema(Base), _schema(New))
    assert report.level == "BACKWARD"
    assert report.required_bump == "minor"


def test_type_widening_and_narrowing():
    class Wide(BaseModel):
        id: float
        name: str

    widen = compare_schemas(_schema(Base), _schema(Wide))
    assert widen.level == "BACKWARD"  # number accepts integer
    narrow = compare_schemas(_schema(Wide), _schema(Base))
    assert narrow.level == "FORWARD"


def test_incompatible_type_change():
    class New(BaseModel):
        id: str
        name: str

    report = compare_schemas(_schema(Base), _schema(New))
    assert report.level == "NONE"
    assert _kinds(report) == {"type"}


def test_enum_values_added_and_removed():
    class Old(BaseModel):
        status: Literal["a", "b"]

    class Added(BaseModel):
        status: Literal["a", "b", "c"]

    class Removed(BaseModel):
        status: Literal["a"]

    assert compare_schemas(_schema(Old), _schema(Added)).level == "BACKWARD"
    removed = compare_schemas(_schema(Old), _schema(Removed))
    assert removed.level == "FORWARD"
    assert removed.required_bump == "major"


@pytest.mark.parametrize(
    ("old_kw", "new_kw", "expected"),
    [
        ({"ge": 0}, {"ge": 1}, "FORWARD"),  # tightened lower bound
        ({"ge": 1}, {"ge": 0}, "BACKWARD"),  # loosened lower bound
        ({"le": 10}, {"le": 5}, "FORWARD"),
        ({}, {"le": 5}, "FORWARD"),
        ({"le": 5}, {}, "BACKWARD"),
    ],
)
def test_numeric_constraints(old_kw, new_kw, expected):
    class Old(BaseModel):
        x: int = Field(**old_kw)

    class New(BaseModel):
        x: int = Field(**new_kw)

    assert compare_schemas(_schema(Old), _schema(New)).level == expected


def test_nullability_changes():
    class Nullable(BaseModel):
        x: int | None

    class NotNull(BaseModel):
        x: int

    assert compare_schemas(_schema(Nullable), _schema(NotNull)).level == "FORWARD"
    assert compare_schemas(_schema(NotNull), _schema(Nullable)).level == "BACKWARD"


def test_pattern_change_is_conservatively_breaking():
    class Old(BaseModel):
        code: str = Field(pattern=r"^\d{3}$")

    class New(BaseModel):
        code: str = Field(pattern=r"^\d{4}$")

    assert compare_schemas(_schema(Old), _schema(New)).level == "NONE"


def test_nested_models_are_followed_through_refs():
    class ItemA(BaseModel):
        qty: int

    class ItemB(BaseModel):
        qty: int
        sku: str

    class OrderA(BaseModel):
        items: list[ItemA]

    class OrderB(BaseModel):
        items: list[ItemB]

    report = compare_schemas(_schema(OrderA), _schema(OrderB))
    assert [c.path for c in report.changes] == ["$.items[].sku"]
    assert report.required_bump == "major"


def test_optional_to_required():
    class Old(BaseModel):
        x: int = 0

    class New(BaseModel):
        x: int

    report = compare_schemas(_schema(Old), _schema(New))
    assert "required" in _kinds(report)
    assert not report.backward
