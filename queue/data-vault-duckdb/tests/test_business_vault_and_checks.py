from datetime import datetime

from conftest import DAY1, DAY2, DAY3, crm, orders, scalar

from datavault.business_vault import build_business_vault, customer_as_of
from datavault.checks import run_checks
from datavault.loader import load_batch

ANNA = ("C1", "Anna Weber", "anna@example.de", "Frankfurt", "consumer")
ANNA_MOVED = ("C1", "Anna Weber", "anna@example.de", "Mainz", "corporate")


def _load_scenario(con):
    """Anna orders on day 1, moves (and upgrades segment) on day 2, orders again on day 3."""
    load_batch(con, "crm_customers", crm(ANNA), DAY1)
    load_batch(
        con,
        "shop_orders",
        orders(("O1", "C1", "P1", datetime(2026, 1, 5, 9), "placed", "web", 1, 10.0)),
        DAY1,
    )
    load_batch(con, "crm_customers", crm(ANNA_MOVED), DAY2)
    load_batch(
        con,
        "shop_orders",
        orders(("O2", "C1", "P1", datetime(2026, 1, 7, 9), "placed", "web", 3, 10.0)),
        DAY3,
    )
    build_business_vault(con)


def test_mart_uses_attributes_valid_at_order_time(con):
    _load_scenario(con)
    rows = con.execute(
        "SELECT order_id, city_at_order, segment_at_order, city_current FROM mart_order_lines "
        "ORDER BY order_id"
    ).fetchall()
    assert rows == [("O1", "Frankfurt", "consumer", "Mainz"), ("O2", "Mainz", "corporate", "Mainz")]


def test_daily_revenue_by_segment_at_order(con):
    _load_scenario(con)
    sql = "SELECT segment, revenue FROM mart_daily_revenue ORDER BY order_date"
    rows = con.execute(sql).fetchall()
    assert [(s, float(r)) for s, r in rows] == [("consumer", 10.0), ("corporate", 30.0)]


def test_pit_table_points_to_correct_version(con):
    _load_scenario(con)
    assert customer_as_of(con, "2026-01-05") == [("C1", "Frankfurt", "consumer")]
    assert customer_as_of(con, "2026-01-07") == [("C1", "Mainz", "corporate")]
    # one row per customer per day: C1 exists on all 3 days
    assert scalar(con, "SELECT count(*) FROM pit_customer") == 3


def test_current_views_return_latest_version(con):
    _load_scenario(con)
    assert scalar(con, "SELECT city FROM bv_customer_current") == "Mainz"


def test_clean_vault_passes_all_checks(con):
    _load_scenario(con)
    assert all(c.passed for c in run_checks(con))


def test_checks_detect_orphans_and_duplicate_versions(con):
    _load_scenario(con)
    con.execute(
        "INSERT INTO link_order_customer VALUES ('x' || repeat('0', 31), 'missing', 'missing', "
        "TIMESTAMP '2026-01-08', 'TEST')"
    )
    con.execute(
        "INSERT INTO sat_customer_crm SELECT customer_hk, load_dts + INTERVAL 1 HOUR, hashdiff, "
        "full_name, email, city, segment, record_source FROM bv_customer_current"
    )
    failed = {c.name: c.violations for c in run_checks(con) if not c.passed}
    assert failed == {
        "link_order_customer: orphan order_hk": 1,
        "link_order_customer: orphan customer_hk": 1,
        "sat_customer_crm: unchanged consecutive versions": 1,
    }
