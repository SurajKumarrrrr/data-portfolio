from deltalake import DeltaTable

from lakehouse.config import LakePaths
from lakehouse.pipeline import run


def test_end_to_end_small_run(tmp_path):
    summary = run(tmp_path, days=3)
    days = summary["days"]
    assert len(days) == 3
    assert summary["replay_of_first_file_skipped"] is True

    # silver row count equals distinct valid orders and grows every day
    counts = [d["silver_rows"] for d in days]
    assert counts == sorted(counts) and counts[0] > 0
    # every bronze row is accounted for: quarantined, deduped, merged or stale
    for d in days:
        merged = d["inserted"] + d["updated"] + d["skipped_stale"]
        assert d["bronze_rows"] == d["malformed"] + d["invalid"] + d["duplicates_in_batch"] + merged

    tt = summary["time_travel"]
    assert set(tt["status_counts_after_day_1"]) == {"created"}
    assert sum(tt["status_counts_latest"].values()) == counts[-1]

    paths = LakePaths(tmp_path)
    assert DeltaTable(paths.gold_daily_revenue).count() > 0
    assert summary["maintenance_quarantine"]["files_after"] == 1


def test_schema_evolves_by_day_five(tmp_path):
    summary = run(tmp_path, days=5)
    assert [d["schema_evolved"] for d in summary["days"]] == [False] * 4 + [True]
    assert {"coupon_code", "discount_pct"} <= set(summary["silver_schema"])
