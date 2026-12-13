import json

from scd2.cli import main


def test_cli_run_end_to_end(tmp_path, capsys):
    db = tmp_path / "wh.duckdb"
    summary = tmp_path / "summary.json"
    code = main(["run", "--customers", "150", "--days", "6", "--db", str(db),
                 "--summary-json", str(summary), "--export-csv", str(tmp_path / "csv")])
    assert code == 0
    s = json.loads(summary.read_text())
    assert s["loads"] == 6 and s["reconciliation_mismatched_keys"] == 0
    assert s["idempotent_rerun"]["rows_before"] == s["idempotent_rerun"]["rows_after"]
    assert len(list((tmp_path / "csv").glob("*.csv"))) == 6
    assert "RESULT: PASS" in capsys.readouterr().out

    assert main(["as-of", "2026-01-03", "--db", str(db)]) == 0
    assert main(["history", "C000001", "--db", str(db)]) == 0
    assert "C000001" in capsys.readouterr().out
