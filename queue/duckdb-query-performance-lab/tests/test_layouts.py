from perflab import layouts


def test_every_pruning_layout_holds_all_rows(con, tmp_path):
    for layout in layouts.PRUNING_LAYOUTS:
        layouts.write_layout(con, layout, tmp_path)
        stats = layouts.layout_stats(con, layout, tmp_path)
        assert stats["rows"] == 60_000
        n = con.execute(f"SELECT count(*) FROM {layout.scan_expr(tmp_path)}").fetchone()[0]
        assert n == 60_000


def test_hive_layout_has_one_folder_per_month(con, tmp_path):
    layout = layouts.PRUNING_LAYOUTS[2]
    layouts.write_layout(con, layout, tmp_path)
    months = {p.parent.relative_to(layout.directory(tmp_path)).as_posix()
              for p in layout.directory(tmp_path).rglob("*.parquet")}
    assert len(months) == 24
    assert "year=2024/month=3" in months


def test_sorted_layout_has_non_overlapping_row_groups(con, tmp_path):
    layout = layouts.row_group_layout(10_240)
    layouts.write_layout(con, layout, tmp_path)
    path = (layout.directory(tmp_path) / "orders.parquet").as_posix()
    ranges = con.execute(
        "SELECT row_group_id, stats_min, stats_max FROM parquet_metadata(?)"
        " WHERE path_in_schema = 'order_date' ORDER BY row_group_id",
        [path],
    ).fetchall()
    assert len(ranges) >= 5
    for (_, _, prev_max), (_, next_min, _) in zip(ranges, ranges[1:], strict=False):
        assert prev_max <= next_min


def test_rewrite_is_idempotent(con, tmp_path):
    layout = layouts.PRUNING_LAYOUTS[0]
    layouts.write_layout(con, layout, tmp_path)
    layouts.write_layout(con, layout, tmp_path)
    assert layouts.layout_stats(con, layout, tmp_path)["files"] == 1


def test_codec_changes_file_size(con, tmp_path):
    sizes = {}
    for codec in ("uncompressed", "zstd"):
        layout = layouts.codec_layout(codec)
        layouts.write_layout(con, layout, tmp_path)
        sizes[codec] = layouts.layout_stats(con, layout, tmp_path)["size_mb"]
    assert sizes["zstd"] < sizes["uncompressed"]
