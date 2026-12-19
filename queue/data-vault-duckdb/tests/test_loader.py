from datetime import datetime

import pandas as pd
import pytest
from conftest import DAY1, DAY2, DAY3, crm, orders, scalar

from datavault.hashing import UNKNOWN_KEY, hash_key
from datavault.loader import OutOfOrderBatchError, load_batch

ANNA = ("C1", "Anna Weber", "anna@example.de", "Frankfurt", "consumer")


def test_hub_deduplicates_normalised_keys(con):
    load_batch(con, "crm_customers", crm(ANNA, (" c1 ", *ANNA[1:]), ("C2", "Leon", "l@x", "Mainz",
               "corporate")), DAY1)
    assert scalar(con, "SELECT count(*) FROM hub_customer") == 2
    assert scalar(con, "SELECT customer_hk FROM hub_customer WHERE customer_id = 'C1'") == hash_key(
        "C1"
    )


def test_reloading_same_batch_is_a_no_op(con):
    first = load_batch(con, "crm_customers", crm(ANNA), DAY1)
    again = load_batch(con, "crm_customers", crm(ANNA), DAY1)
    assert first.total_inserted == 2
    assert again.total_inserted == 0
    assert scalar(con, "SELECT count(*) FROM sat_customer_crm") == 1


def test_satellite_only_stores_changes(con):
    load_batch(con, "crm_customers", crm(ANNA), DAY1)
    moved = (*ANNA[:3], "Mainz", ANNA[4])
    load_batch(con, "crm_customers", crm(moved), DAY2)
    load_batch(con, "crm_customers", crm(moved), DAY3)  # unchanged re-send
    history = con.execute(
        "SELECT city FROM sat_customer_crm ORDER BY load_dts"
    ).fetchall()
    assert [r[0] for r in history] == ["Frankfurt", "Mainz"]


def test_reverting_to_old_value_creates_new_version(con):
    load_batch(con, "crm_customers", crm(ANNA), DAY1)
    load_batch(con, "crm_customers", crm((*ANNA[:3], "Mainz", ANNA[4])), DAY2)
    load_batch(con, "crm_customers", crm(ANNA), DAY3)
    assert scalar(con, "SELECT count(*) FROM sat_customer_crm") == 3


def test_last_row_wins_within_a_batch(con):
    load_batch(con, "crm_customers", crm(ANNA, (*ANNA[:3], "Hanau", ANNA[4])), DAY1)
    assert scalar(con, "SELECT city FROM sat_customer_crm") == "Hanau"


def test_older_batch_is_rejected(con):
    load_batch(con, "crm_customers", crm(ANNA), DAY2)
    with pytest.raises(OutOfOrderBatchError):
        load_batch(con, "crm_customers", crm(ANNA), DAY1)


def test_missing_column_is_rejected_and_nothing_loaded(con):
    with pytest.raises(ValueError, match="segment"):
        load_batch(con, "crm_customers", crm(ANNA).drop(columns="segment"), DAY1)
    assert scalar(con, "SELECT count(*) FROM hub_customer") == 0


def test_failed_batch_rolls_back_everything(con):
    bad = crm(ANNA)
    bad["full_name"] = None
    con.execute("ALTER TABLE sat_customer_crm ALTER full_name SET NOT NULL")
    with pytest.raises(Exception, match="NOT NULL"):
        load_batch(con, "crm_customers", bad, DAY1)
    assert scalar(con, "SELECT count(*) FROM hub_customer") == 0
    assert scalar(con, "SELECT count(*) FROM load_audit") == 0


def test_orders_populate_hubs_links_and_satellites(con):
    ts = datetime(2026, 1, 5, 10, 30)
    batch = orders(
        ("O1", "c1", "P1", ts, "placed", "web", 2, 9.99),
        ("O1", "C1", "P2", ts, "placed", "web", 1, 4.50),
        ("O2", None, "P1", ts, "placed", "app", 1, 9.99),
    )
    result = load_batch(con, "shop_orders", batch, DAY1)
    assert result.inserted["hub_order"] == 2
    assert result.inserted["hub_customer"] == 2  # C1 and the unknown member
    assert result.inserted["link_order_product"] == 3
    assert result.inserted["link_order_customer"] == 2
    assert result.inserted["sat_order_shop"] == 2
    assert scalar(
        con, "SELECT count(*) FROM hub_customer WHERE customer_id = ?", [UNKNOWN_KEY]
    ) == 1
    total = scalar(con, "SELECT sum(quantity * unit_price) FROM sat_order_line")
    assert float(total) == pytest.approx(34.47)


def test_status_change_adds_order_version_but_not_line_versions(con):
    ts = datetime(2026, 1, 5, 10, 30)
    load_batch(con, "shop_orders", orders(("O1", "C1", "P1", ts, "placed", "web", 2, 9.99)), DAY1)
    res = load_batch(
        con, "shop_orders", orders(("O1", "C1", "P1", ts, "shipped", "web", 2, 9.99)), DAY2
    )
    assert res.inserted["sat_order_shop"] == 1
    assert res.inserted["sat_order_line"] == 0
    assert res.inserted["hub_order"] == 0


def test_audit_records_every_target(con):
    load_batch(con, "crm_customers", crm(ANNA), DAY1)
    rows = con.execute("SELECT target, rows_inserted FROM load_audit ORDER BY target").fetchall()
    assert rows == [("hub_customer", 1), ("sat_customer_crm", 1)]


def test_empty_extract_loads_nothing(con):
    empty = pd.DataFrame(columns=["customer_id", "full_name", "email", "city", "segment"])
    assert load_batch(con, "crm_customers", empty, DAY1).total_inserted == 0
