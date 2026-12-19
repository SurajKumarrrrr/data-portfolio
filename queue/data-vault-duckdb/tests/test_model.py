import pytest

from datavault.model import (
    HUB_CUSTOMER,
    HUB_ORDER,
    HUB_PRODUCT,
    LINK_ORDER_PRODUCT,
    SAT_CUSTOMER_CRM,
    SOURCES_BY_NAME,
    Source,
    satellite_ddl,
)


def test_all_tables_are_created(con):
    sql = "SELECT table_name FROM information_schema.tables"
    tables = {r[0] for r in con.execute(sql).fetchall()}
    assert {"hub_customer", "link_order_product", "sat_order_line", "load_audit"} <= tables


def test_create_is_idempotent(con):
    from datavault.model import create_raw_vault

    create_raw_vault(con)  # second call must not fail


def test_source_derives_hubs_from_links_and_link_satellites():
    shop = SOURCES_BY_NAME["shop_orders"]
    assert {h.name for h in shop.hubs()} == {HUB_ORDER.name, HUB_CUSTOMER.name, HUB_PRODUCT.name}
    assert LINK_ORDER_PRODUCT in shop.links()


def test_validate_rejects_missing_columns():
    bad = Source("bad", "X", (("customer_id", "VARCHAR"),), (HUB_CUSTOMER, SAT_CUSTOMER_CRM))
    with pytest.raises(ValueError, match="email"):
        bad.validate()


def test_satellite_primary_key_is_parent_and_load_date():
    assert "PRIMARY KEY (customer_hk, load_dts)" in satellite_ddl(SAT_CUSTOMER_CRM)
