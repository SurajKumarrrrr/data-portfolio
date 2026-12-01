from __future__ import annotations

from ingest.sink import DuckDBSink

ROW = {"id": 1, "customer_id": 9, "amount": 10.5, "status": "created",
       "updated_at": "2026-01-01T10:00:00Z"}


def test_insert_update_and_replay_counts(sink: DuckDBSink):
    assert sink.upsert([ROW], "r1").inserted == 1
    newer = ROW | {"status": "paid", "updated_at": "2026-01-01T11:00:00Z"}
    counts = sink.upsert([newer], "r2")
    assert (counts.inserted, counts.updated, counts.unchanged) == (0, 1, 0)
    assert sink.upsert([newer], "r3").unchanged == 1  # replay is a no-op
    assert sink.snapshot()[1] == ("2026-01-01T11:00:00Z", "paid", 10.5)


def test_older_version_never_overwrites_newer(sink: DuckDBSink):
    sink.upsert([ROW | {"status": "shipped", "updated_at": "2026-01-02T00:00:00Z"}], "r1")
    counts = sink.upsert([ROW], "r2")
    assert counts.unchanged == 1
    assert sink.snapshot()[1][1] == "shipped"


def test_empty_page_and_run_log(sink: DuckDBSink):
    assert sink.upsert([], "r").inserted == 0
    sink.log_run({"run_id": "r", "mode": "full", "since": None, "new_watermark": None,
                  "pages": 0, "fetched": 0, "inserted": 0, "updated": 0, "unchanged": 0,
                  "retries": 0})
    assert sink.con.execute("SELECT count(*) FROM ingestion_runs").fetchone()[0] == 1


def test_file_backed_db_persists(tmp_path):
    path = tmp_path / "db" / "orders.duckdb"
    s = DuckDBSink(path)
    s.upsert([ROW], "r1")
    s.close()
    s2 = DuckDBSink(path)
    assert s2.row_count() == 1
    s2.close()
