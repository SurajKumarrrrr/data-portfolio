from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer

from ingest import cli, demo
from ingest.server import build_handler
from ingest.source_api import FakeOrdersAPI


def test_demo_end_to_end(tmp_path, capsys):
    demo.main(["--out", str(tmp_path)])
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["lookback_15"]["reconcile"]["ok"] is True
    assert report["lookback_15"]["crashes"] == 1
    assert report["lookback_0"]["reconcile"]["ok"] is False
    assert "Reconcile" in capsys.readouterr().out


def test_cli_against_real_http_server(tmp_path, capsys):
    api = FakeOrdersAPI(n_initial=120, max_page_size=50, failure_rate=0.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(api))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        args = ["--base-url", url, "--db", str(tmp_path / "o.duckdb"),
                "--state", str(tmp_path / "s.json"), "--page-size", "50"]
        cli.main(args)
    finally:
        server.shutdown()
    out = capsys.readouterr().out
    assert "rows in orders table: 120" in out
