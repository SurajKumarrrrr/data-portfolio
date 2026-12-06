import json

from dataprof.cli import EXIT_ALERTS, EXIT_OK, EXIT_USAGE, main


def test_cli_writes_html_and_json(messy_csv, tmp_path, capsys):
    html, js = tmp_path / "r.html", tmp_path / "r.json"
    code = main([str(messy_csv), "-o", str(html), "--json", str(js)])
    assert code == EXIT_OK
    page = html.read_text()
    assert page.startswith("<!doctype html>")
    assert "legacy_coupon" in page and "<svg" in page
    assert "<script" not in page  # fully static, no JS
    data = json.loads(js.read_text())
    assert data["total_rows"] == 3_674
    assert any(a["rule"] == "duplicate_rows" for a in data["alerts"])
    assert "alerts:" in capsys.readouterr().out


def test_default_output_path(messy_csv):
    assert main([str(messy_csv), "-q"]) == EXIT_OK
    assert messy_csv.with_name("orders_profile.html").exists()


def test_fail_on_gate(messy_csv, clean_csv):
    assert main([str(messy_csv), "--no-html", "-q", "--fail-on", "error"]) == EXIT_ALERTS
    assert (
        main([str(clean_csv), "--no-html", "-q", "--fail-on", "warning",
              "--ignore", "missing:review_text"])
        == EXIT_OK
    )


def test_ignore_can_unblock_gate(messy_csv):
    args = [str(messy_csv), "--no-html", "-q", "--fail-on", "error"]
    assert main([*args, "--ignore", "empty_column"]) == EXIT_OK


def test_usage_errors(tmp_path, capsys):
    assert main([str(tmp_path / "missing.csv"), "-q"]) == EXIT_USAGE
    bad = tmp_path / "x.json"
    bad.write_text("{}")
    assert main([str(bad), "-q"]) == EXIT_USAGE
    assert "error:" in capsys.readouterr().err


def test_sample_flag(messy_csv, tmp_path):
    js = tmp_path / "s.json"
    assert main([str(messy_csv), "--no-html", "-q", "--sample", "1000", "--json", str(js)]) == 0
    data = json.loads(js.read_text())
    assert data["sampled"] is True and data["profiled_rows"] == 1000
