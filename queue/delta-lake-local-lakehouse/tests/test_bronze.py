from datetime import date

from deltalake import DeltaTable

from lakehouse import bronze


def _landing(tmp_path, name="orders_2026-11-01.jsonl", lines=("{}", "not json", "")):
    path = tmp_path / name
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_batch_date_from_filename(tmp_path):
    assert bronze.batch_date_from_filename(tmp_path / "orders_2026-11-03.jsonl") == date(
        2026, 11, 3
    )


def test_ingest_keeps_raw_lines_and_skips_blank(tmp_path):
    table = tmp_path / "bronze"
    written = bronze.ingest_file(_landing(tmp_path), table)
    assert written == 2
    rows = DeltaTable(table).to_pyarrow_dataset().to_table().to_pylist()
    assert {r["raw"] for r in rows} == {"{}", "not json"}
    assert {r["_batch_date"] for r in rows} == {date(2026, 11, 1)}


def test_ingest_is_idempotent(tmp_path):
    table = tmp_path / "bronze"
    path = _landing(tmp_path)
    assert bronze.ingest_file(path, table) == 2
    assert bronze.ingest_file(path, table) == 0
    assert DeltaTable(table).count() == 2
    assert DeltaTable(table).version() == 0


def test_read_batch_returns_only_one_partition(tmp_path):
    table = tmp_path / "bronze"
    bronze.ingest_file(_landing(tmp_path, "orders_2026-11-01.jsonl", ("a",)), table)
    bronze.ingest_file(_landing(tmp_path, "orders_2026-11-02.jsonl", ("b", "c")), table)
    assert bronze.read_batch(table, date(2026, 11, 2)).column("raw").to_pylist() == ["b", "c"]
