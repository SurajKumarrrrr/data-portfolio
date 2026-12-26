from collineage import build_lineage, load_project
from collineage.lineage import ColumnEdge


def edges_into(graph, table, column):
    return {(e.src, e.kind) for e in graph.result.edges if e.dst == f"{table}.{column}"}


def test_example_resolves_without_errors(warehouse_graph):
    res = warehouse_graph.result
    assert res.ok
    assert res.warnings == []
    assert len(res.columns["fct_orders"]) == 11


def test_rename_transform_and_direct(warehouse_graph):
    assert edges_into(warehouse_graph, "stg_customers", "customer_id") == {
        ("raw.customers.id", "rename")
    }
    assert edges_into(warehouse_graph, "stg_customers", "full_name") == {
        ("raw.customers.first_name", "transform"),
        ("raw.customers.last_name", "transform"),
    }
    assert edges_into(warehouse_graph, "stg_orders", "customer_id") == {
        ("raw.orders.customer_id", "direct")
    }


def test_star_expansion_through_join(warehouse_graph):
    # int_order_items_enriched selects i.* — every column of stg_order_items must flow through
    cols = warehouse_graph.result.columns["int_order_items_enriched"]
    for col in warehouse_graph.result.columns["stg_order_items"]:
        assert col in cols
        assert edges_into(warehouse_graph, "int_order_items_enriched", col) == {
            (f"stg_order_items.{col}", "direct")
        }


def test_cte_select_star_is_traced_to_physical_table(warehouse_graph):
    assert edges_into(warehouse_graph, "fct_orders", "items_revenue") == {
        ("int_order_totals.items_revenue", "direct")
    }


def test_aggregates_and_count_star(warehouse_graph):
    assert edges_into(warehouse_graph, "int_order_totals", "items_revenue") == {
        ("int_order_items_enriched.line_revenue", "aggregate")
    }
    assert edges_into(warehouse_graph, "int_order_totals", "item_count") == set()


def test_filter_columns_are_tracked_separately(warehouse_graph):
    filters = warehouse_graph.result.filter_references("mart_revenue_daily")
    assert ("fct_orders", "status") in filters
    joins = warehouse_graph.result.filter_references("int_order_items_enriched")
    assert ("stg_products", "product_id") in joins


def test_unknown_column_errors_and_downstream_is_skipped(make_project):
    root = make_project(
        stg="select o.id, o.missing_col from raw.orders as o",
        mart="select s.id from stg as s",
    )
    res = build_lineage(load_project(root))
    assert "stg" in res.errors and "missing_col" in res.errors["stg"]
    assert res.skipped == {"mart": "upstream failed: stg"}
    assert not res.ok


def test_unknown_table_and_duplicate_output(make_project):
    root = make_project(
        a="select x.id from nowhere as x",
        b="select o.id, o.customer_id as id from raw.orders as o",
    )
    res = build_lineage(load_project(root))
    assert res.errors["a"] == "unknown table(s): nowhere"
    assert "duplicate output column" in res.errors["b"]


def test_strongest_kind_wins_for_multiple_paths(make_project):
    root = make_project(
        m="""
        with t as (select o.amount, sum(o.amount) over () as total from raw.orders as o)
        select t.amount, t.amount / t.total as share from t
        """
    )
    res = build_lineage(load_project(root))
    assert ColumnEdge("raw.orders", "amount", "m", "share", "aggregate") in res.edges
    assert ColumnEdge("raw.orders", "amount", "m", "amount", "direct") in res.edges


def test_unnamed_expression_warns(make_project):
    root = make_project(m="select o.amount * 2 from raw.orders as o")
    res = build_lineage(load_project(root))
    assert res.ok
    assert any("unnamed expression" in w for w in res.warnings)
