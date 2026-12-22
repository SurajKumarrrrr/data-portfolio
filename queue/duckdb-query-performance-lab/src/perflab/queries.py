"""SQL used by the experiments. ``{orders}``, ``{customers}``, ``{products}`` are table
expressions filled in per layout, so every layout runs exactly the same logical query."""

from __future__ import annotations

PRUNING_QUERIES: dict[str, str] = {
    # Date range on the raw column: prunes via min/max statistics, not via folder names.
    "month_by_date": """
        SELECT count(*) AS orders, round(sum(amount), 2) AS revenue
        FROM {orders}
        WHERE order_date >= DATE '2024-03-01' AND order_date < DATE '2024-04-01'
          AND status = 'completed'
    """,
    # Same month expressed on the partition columns: lets hive pruning skip whole files.
    "month_by_partition": """
        SELECT count(*) AS orders, round(sum(amount), 2) AS revenue
        FROM {orders}
        WHERE year = 2024 AND month = 3 AND status = 'completed'
    """,
    "one_week": """
        SELECT channel, count(*) AS orders, round(sum(amount), 2) AS revenue
        FROM {orders}
        WHERE order_date BETWEEN DATE '2024-06-10' AND DATE '2024-06-16'
        GROUP BY channel
    """,
    "one_customer": """
        SELECT count(*) AS orders, round(sum(amount), 2) AS revenue
        FROM {orders}
        WHERE customer_id = 4242
    """,
    "full_scan_agg": """
        SELECT year, channel, count(*) AS orders, round(sum(amount), 2) AS revenue
        FROM {orders}
        GROUP BY year, channel
    """,
}

# Deliberately written in a bad order: the first join (customers) keeps ~83% of the
# fact rows, while the products filter keeps well under 1%. A cost-based join order
# should join the selective dimension first; a left-deep plan in written order cannot.
STAR_JOIN = """
    SELECT c.country, count(*) AS orders, round(sum(o.amount), 2) AS revenue
    FROM {orders} AS o
    JOIN {customers} AS c ON o.customer_id = c.customer_id
    JOIN {products} AS p ON o.product_id = p.product_id
    WHERE c.country IN ('DE', 'AT', 'CH', 'FR', 'NL')
      AND p.category = 'Pets'
      AND p.unit_price > 100
    GROUP BY c.country
"""

FULL_SCAN = PRUNING_QUERIES["full_scan_agg"]
POINT_RANGE = PRUNING_QUERIES["one_week"]
