import pytest


def test_impact_of_raw_shipping_cost(warehouse_graph):
    impact = warehouse_graph.impact("raw.orders.shipping_cost")
    assert impact.downstream["fct_orders"] == ["is_fully_paid", "order_total", "shipping_cost"]
    assert "mart_revenue_daily.revenue" in impact.exposed
    assert "mart_country_revenue.revenue" in impact.exposed
    assert impact.n_columns == 10


def test_impact_includes_filter_only_consumers(warehouse_graph):
    impact = warehouse_graph.impact("raw.orders.status")
    assert impact.downstream == {"fct_orders": ["status"], "stg_orders": ["status"]}
    assert impact.filter_models == ["dim_customers", "mart_revenue_daily"]
    assert "mart_revenue_daily" in impact.models


def test_root_sources_of_mart_revenue(warehouse_graph):
    assert warehouse_graph.root_sources("mart_revenue_daily.revenue") == [
        "raw.order_items.discount_pct",
        "raw.order_items.quantity",
        "raw.order_items.unit_price",
        "raw.orders.shipping_cost",
    ]


def test_hygiene_reports(warehouse_graph):
    assert warehouse_graph.unused_source_columns() == ["raw.orders._loaded_at"]
    dead = warehouse_graph.dead_end_columns()
    assert "stg_products.sku" in dead
    assert not any(c.startswith(("fct_orders.", "dim_customers.")) for c in dead)


def test_public_models_are_marts(warehouse_graph):
    assert warehouse_graph.public_models() == {
        "dim_customers", "fct_orders", "mart_country_revenue",
        "mart_product_performance", "mart_revenue_daily",
    }


def test_stats_and_longest_path(warehouse_graph):
    stats = warehouse_graph.stats()
    assert stats["models"] == 13
    assert stats["edges"] == sum(stats["edges_by_kind"].values())
    assert stats["longest_path"][0].startswith("raw.")
    assert stats["longest_path"][-1].startswith("mart_")


def test_unknown_column_raises(warehouse_graph):
    with pytest.raises(KeyError):
        warehouse_graph.impact("fct_orders.nope")
