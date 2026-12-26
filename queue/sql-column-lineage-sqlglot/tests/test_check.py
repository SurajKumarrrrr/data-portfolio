from collineage import build_lineage, load_project
from collineage.check import compare
from collineage.project import apply_overlay
from tests.conftest import CHANGES, WAREHOUSE


def run(base_root, head_root):
    return compare(build_lineage(load_project(base_root)), build_lineage(load_project(head_root)))


def test_breaking_change_fails(tmp_path):
    head = apply_overlay(WAREHOUSE, CHANGES / "breaking", tmp_path / "head")
    report = run(WAREHOUSE, head)
    assert report.failed()
    errors = {f.model for f in report.by_severity("error")}
    assert errors == {"fct_orders", "dim_customers", "mart_revenue_daily", "mart_country_revenue"}
    fct = next(f for f in report.findings if f.model == "fct_orders")
    assert "stg_orders.status" in fct.message


def test_additive_change_passes(tmp_path):
    head = apply_overlay(WAREHOUSE, CHANGES / "additive", tmp_path / "head")
    report = run(WAREHOUSE, head)
    assert not report.failed(strict=True)
    assert report.counts() == {"error": 0, "warning": 0, "info": 1}


def test_public_column_removed_and_type_change_warn(make_project, tmp_path):
    base = make_project(
        root=tmp_path / "base",
        mart_x="select o.id, o.amount, o.status from raw.orders as o",
    )
    head = make_project(
        root=tmp_path / "head",
        mart_x="select o.id, cast(o.amount as integer) as amount from raw.orders as o",
    )
    report = run(base, head)
    messages = [f.message for f in report.by_severity("warning")]
    assert any("public column `status` removed" in m for m in messages)
    assert any("type of `amount` changed" in m for m in messages)
    assert not report.failed()
    assert report.failed(strict=True)


def test_lineage_change_of_public_column_warns(make_project, tmp_path):
    base = make_project(root=tmp_path / "base", m="select o.amount as v from raw.orders as o")
    head = make_project(
        root=tmp_path / "head", m="select o.customer_id * 1.0 as v from raw.orders as o"
    )
    report = run(base, head)
    msgs = [f.message for f in report.by_severity("warning")]
    assert any("+[raw.orders.customer_id] -[raw.orders.amount]" in m for m in msgs)


def test_no_change_has_no_findings():
    report = run(WAREHOUSE, WAREHOUSE)
    assert report.findings == []
