import json

from collineage import build_lineage, load_project
from collineage.cli import main
from collineage.verify import verify_with_duckdb
from tests.conftest import CHANGES, WAREHOUSE


def test_inferred_column_names_match_duckdb():
    report = verify_with_duckdb(build_lineage(load_project(WAREHOUSE)))
    assert report.models_checked == 13
    assert report.ok
    assert report.types_match > report.columns_checked // 2


def test_cli_build_writes_reports(tmp_path, capsys):
    code = main(["build", str(WAREHOUSE), "--out", str(tmp_path),
                 "--focus", "mart_revenue_daily.revenue"])
    assert code == 0
    data = json.loads((tmp_path / "lineage.json").read_text())
    assert data["stats"]["models"] == 13
    assert data["models"]["stg_orders"]["path"] == "models/staging/stg_orders.sql"
    md = (tmp_path / "lineage.md").read_text()
    assert "```mermaid" in md and "Trace: `mart_revenue_daily.revenue`" in md


def test_cli_check_exit_codes(tmp_path):
    out = tmp_path / "comment.md"
    assert main(["check", "--base", str(WAREHOUSE), "--overlay",
                 str(CHANGES / "breaking"), "--out", str(out)]) == 1
    assert "Lineage check: FAILED" in out.read_text()
    assert main(["check", "--base", str(WAREHOUSE), "--overlay",
                 str(CHANGES / "additive")]) == 0


def test_cli_impact_and_unknown_column(capsys):
    assert main(["impact", str(WAREHOUSE), "raw.orders.status"]) == 0
    assert "dim_customers, mart_revenue_daily" in capsys.readouterr().out
    assert main(["trace", str(WAREHOUSE), "nope.nope"]) == 2
