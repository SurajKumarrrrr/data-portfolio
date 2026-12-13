from conftest import D1, D2, snap

from scd2.generator import generate_snapshots
from scd2.quality import reconcile, run_checks

BASE = snap(
    ("C1", "Anna Müller", "anna@example.de", "Frankfurt am Main", "consumer"),
    ("C2", "Leon Weber", "leon@example.de", "Mainz", "corporate"),
)


def failing(con):
    return {c.name for c in run_checks(con) if not c.passed}


def test_full_synthetic_history_passes_all_checks_and_reconciles(loader, con):
    snaps = generate_snapshots(400, 20, seed=1)
    for day, df in snaps:
        loader.load_snapshot(df, day)
    assert failing(con) == set()
    mismatches = reconcile(con, snaps)
    assert len(mismatches) == 20 and sum(mismatches.values()) == 0
    totals = con.execute(
        "SELECT sum(changed), sum(deleted), sum(reactivated), sum(type1_updates) FROM load_audit"
    ).fetchone()
    assert all(t > 0 for t in totals), "generator should exercise every code path"


def test_checks_detect_two_current_rows(loader, con):
    loader.load_snapshot(BASE, D1)
    con.execute("UPDATE dim_customer SET valid_to = DATE '2026-03-05', is_current = FALSE "
                "WHERE customer_id = 'C1'")
    assert failing(con) == {"one_current_row_per_key"}


def test_checks_detect_overlap_and_bad_interval(loader, con):
    loader.load_snapshot(BASE, D1)
    moved = BASE.copy()
    moved.loc[0, "city"] = "Hanau"
    loader.load_snapshot(moved, D2)
    con.execute("UPDATE dim_customer SET valid_to = DATE '2026-03-10' "
                "WHERE customer_id = 'C1' AND NOT is_current")
    assert failing(con) == {"no_gaps_or_overlaps"}
    con.execute("UPDATE dim_customer SET valid_to = valid_from "
                "WHERE customer_id = 'C1' AND NOT is_current")
    assert "valid_interval" in failing(con)


def test_checks_detect_duplicate_versions_and_type1_drift(loader, con):
    loader.load_snapshot(BASE, D1)
    moved = BASE.copy()
    moved.loc[0, "city"] = "Hanau"
    loader.load_snapshot(moved, D2)
    con.execute("UPDATE dim_customer SET row_hash = 'x' WHERE customer_id = 'C1'")
    con.execute("UPDATE dim_customer SET name = 'Other' WHERE customer_id = 'C1' AND is_current")
    assert failing(con) == {"no_consecutive_duplicate_versions",
                            "type1_consistent_across_versions"}


def test_reconcile_detects_tampered_history(loader, con):
    snaps = [(D1, BASE), (D2, BASE)]
    for day, df in snaps:
        loader.load_snapshot(df, day)
    assert reconcile(con, snaps) == {D1: 0, D2: 0}
    con.execute("UPDATE dim_customer SET city = 'Berlin' WHERE customer_id = 'C2'")
    assert reconcile(con, snaps) == {D1: 1, D2: 1}
