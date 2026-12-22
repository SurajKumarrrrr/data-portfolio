import json

from perflab import cli, report


def test_table_formats_values():
    md = report.table([{"a": 1234, "b": 1.5, "c": None, "d": True}])
    assert "| a | b | c | d |" in md
    assert "| 1,234 | 1.50 | – | yes |" in md


def test_table_empty():
    assert report.table([]) == "_no rows_\n"


def test_render_and_write(lab_results, tmp_path):
    json_path, md_path = report.write(lab_results, tmp_path)
    assert json.loads(json_path.read_text())["meta"]["rows"] == 60_000
    md = md_path.read_text()
    for heading in ("Layout and pruning", "Row group size", "Compression codec", "Optimizer"):
        assert heading in md
    assert "CROSS_PRODUCT = yes" in md


def test_cli_end_to_end(tmp_path, capsys):
    rc = cli.main([
        "--rows", "20000", "--repeats", "1",
        "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out"),
    ])
    assert rc == 0
    assert (tmp_path / "out" / "results.md").exists()
    assert "Wrote" in capsys.readouterr().out
