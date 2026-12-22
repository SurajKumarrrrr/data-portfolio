from pathlib import Path

from perflab import layouts
from perflab.profiling import parse_profile, plan_operator_names, profile_query
from perflab.queries import PRUNING_QUERIES

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_v2_profile():
    p = parse_profile((FIXTURES / "profile_v2.json").read_text())
    assert [op.type for op in p.operators] == ["HASH_JOIN", "TABLE_SCAN", "TABLE_SCAN"]
    assert p.rows_scanned == 530
    assert p.row_groups_scanned == 3
    assert p.row_groups_total == 6
    assert p.files_scanned == (2, 13)
    assert p.join_rows == 120
    assert p.join_sequence() == ["HASH_JOIN:120"]
    assert p.bytes_read == 4096


def test_parse_legacy_profile_keys():
    p = parse_profile((FIXTURES / "profile_legacy.json").read_text())
    assert p.total_rows == 1003
    assert p.rows_scanned == 1000
    assert p.row_groups_scanned is None
    assert p.files_scanned is None
    assert p.bytes_read is None


def test_sorted_file_prunes_row_groups_unsorted_does_not(con, tmp_path):
    unsorted = layouts.Layout("u", "unsorted", row_group_size=10_240)
    sorted_ = layouts.row_group_layout(10_240)
    groups = {}
    for layout in (unsorted, sorted_):
        layouts.write_layout(con, layout, tmp_path)
        sql = PRUNING_QUERIES["one_week"].format(orders=layout.scan_expr(tmp_path))
        p = profile_query(con, sql)
        groups[layout.name] = (p.row_groups_scanned, p.row_groups_total)
    assert groups["u"][0] == groups["u"][1]
    assert groups[sorted_.name][0] < groups[sorted_.name][1]


def test_hive_partition_filter_reads_one_file(con, tmp_path):
    layout = layouts.PRUNING_LAYOUTS[2]
    layouts.write_layout(con, layout, tmp_path)
    by_part = PRUNING_QUERIES["month_by_partition"].format(orders=layout.scan_expr(tmp_path))
    by_date = PRUNING_QUERIES["month_by_date"].format(orders=layout.scan_expr(tmp_path))
    assert profile_query(con, by_part).files_scanned == (1, 24)
    assert profile_query(con, by_date).files_scanned == (24, 24)


def test_plain_explain_does_not_execute(con):
    names = plan_operator_names(con, "SELECT count(*) FROM src_orders WHERE amount > 10")
    assert any("SCAN" in n or "PARQUET" in n or "ARROW" in n for n in names)
