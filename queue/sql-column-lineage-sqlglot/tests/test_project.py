from pathlib import Path

import pytest

from collineage.project import ProjectError, apply_overlay, load_project
from tests.conftest import CHANGES, WAREHOUSE


def test_loads_example_warehouse():
    project = load_project(WAREHOUSE)
    assert len(project.models) == 13
    assert "raw.orders" in project.sources
    assert project.models["stg_orders"].layer == "staging"
    assert project.models["fct_orders"].refs == {
        "stg_orders", "int_order_totals", "int_order_payments"
    }


def test_cte_names_are_not_dependencies():
    project = load_project(WAREHOUSE)
    assert "totals" not in project.models["fct_orders"].refs
    assert "customer_orders" not in project.models["dim_customers"].refs


def test_topological_order_respects_dependencies():
    project = load_project(WAREHOUSE)
    order = project.topological_order()
    position = {name: i for i, name in enumerate(order)}
    for name in project.models:
        for dep in project.model_deps(name):
            assert position[dep] < position[name]


def test_cycle_is_detected(make_project):
    root = make_project(a="select b.x from b", b="select a.x from a")
    with pytest.raises(ProjectError, match="cycle"):
        load_project(root).topological_order()


def test_duplicate_model_names_rejected(make_project):
    root = make_project(a="select 1 as x")
    (root / "models" / "sub").mkdir()
    (root / "models" / "sub" / "a.sql").write_text("select 2 as x")
    with pytest.raises(ProjectError, match="duplicate"):
        load_project(root)


def test_parse_error_and_non_select_are_captured(make_project):
    root = make_project(bad="select from where", ddl="create table t (x int)")
    project = load_project(root)
    assert project.models["bad"].parse_error
    assert "exactly one SELECT" in project.models["ddl"].parse_error


def test_overlay_replaces_only_changed_files(tmp_path: Path):
    head = apply_overlay(WAREHOUSE, CHANGES / "breaking", tmp_path / "head")
    changed = (head / "models" / "staging" / "stg_orders.sql").read_text()
    assert "shipping_fee" in changed
    assert (head / "models" / "marts" / "fct_orders.sql").read_text() == (
        WAREHOUSE / "models" / "marts" / "fct_orders.sql"
    ).read_text()
