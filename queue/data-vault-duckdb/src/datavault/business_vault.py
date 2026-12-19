"""Business vault and information marts built on top of the raw vault.

* ``bv_*_current`` views: latest satellite version per key (what most dashboards want).
* ``pit_customer``: point-in-time table, one row per customer per day pointing at the
  satellite version valid at the end of that day. Makes "as of date X" queries simple
  equi-joins instead of window functions.
* ``mart_order_lines``: order-line fact with customer attributes both *as of the order
  timestamp* (ASOF join) and *current*, so the difference can be measured.
* ``mart_daily_revenue``: daily revenue per customer segment at order time.
"""

from __future__ import annotations

import duckdb

CURRENT_VIEWS = {
    "bv_customer_current": """
        SELECT h.customer_id, s.*
        FROM hub_customer h
        JOIN sat_customer_crm s USING (customer_hk)
        QUALIFY row_number() OVER (PARTITION BY s.customer_hk ORDER BY s.load_dts DESC) = 1
    """,
    "bv_product_current": """
        SELECT h.product_code, s.*
        FROM hub_product h
        JOIN sat_product_catalog s USING (product_hk)
        QUALIFY row_number() OVER (PARTITION BY s.product_hk ORDER BY s.load_dts DESC) = 1
    """,
    "bv_order_current": """
        SELECT h.order_id, s.*
        FROM hub_order h
        JOIN sat_order_shop s USING (order_hk)
        QUALIFY row_number() OVER (PARTITION BY s.order_hk ORDER BY s.load_dts DESC) = 1
    """,
}

GHOST_LDTS = "TIMESTAMP '1900-01-01 00:00:00'"

PIT_CUSTOMER_SQL = f"""
CREATE OR REPLACE TABLE pit_customer AS
WITH bounds AS (
    SELECT CAST(min(load_dts) AS DATE) AS first_day, CAST(max(load_dts) AS DATE) AS last_day
    FROM load_audit
), snaps AS (
    SELECT CAST(g.d AS DATE) AS snapshot_date,
           CAST(g.d AS TIMESTAMP) + INTERVAL 1 DAY AS snapshot_end
    FROM bounds, generate_series(bounds.first_day, bounds.last_day, INTERVAL 1 DAY) AS g(d)
), grid AS (
    SELECT s.snapshot_date, s.snapshot_end, h.customer_hk
    FROM snaps s JOIN hub_customer h ON h.load_dts < s.snapshot_end
)
SELECT g.snapshot_date,
       g.customer_hk,
       coalesce(max(sat.load_dts), {GHOST_LDTS}) AS sat_customer_crm_ldts
FROM grid g
LEFT JOIN sat_customer_crm sat
       ON sat.customer_hk = g.customer_hk AND sat.load_dts < g.snapshot_end
GROUP BY g.snapshot_date, g.customer_hk
"""

MART_ORDER_LINES_SQL = """
CREATE OR REPLACE TABLE mart_order_lines AS
WITH line AS (
    SELECT lop.order_product_hk, lop.order_hk, lop.product_hk, sol.quantity, sol.unit_price
    FROM link_order_product lop
    JOIN sat_order_line sol USING (order_product_hk)
    QUALIFY row_number() OVER (PARTITION BY sol.order_product_hk ORDER BY sol.load_dts DESC) = 1
), enriched AS (
    SELECT line.*, o.order_id, o.order_ts, o.status, o.channel, loc.customer_hk
    FROM line
    JOIN bv_order_current o ON o.order_hk = line.order_hk
    JOIN link_order_customer loc ON loc.order_hk = line.order_hk
)
SELECT e.order_id,
       hp.product_code,
       hc.customer_id,
       e.order_ts,
       e.status,
       e.channel,
       e.quantity,
       e.unit_price,
       e.quantity * e.unit_price AS revenue,
       coalesce(asof_c.city, 'unknown') AS city_at_order,
       coalesce(asof_c.segment, 'unknown') AS segment_at_order,
       coalesce(cur.city, 'unknown') AS city_current,
       coalesce(cur.segment, 'unknown') AS segment_current
FROM enriched e
JOIN hub_product hp ON hp.product_hk = e.product_hk
JOIN hub_customer hc ON hc.customer_hk = e.customer_hk
ASOF LEFT JOIN sat_customer_crm asof_c
       ON asof_c.customer_hk = e.customer_hk AND e.order_ts >= asof_c.load_dts
LEFT JOIN bv_customer_current cur ON cur.customer_hk = e.customer_hk
"""

MART_DAILY_REVENUE_SQL = """
CREATE OR REPLACE VIEW mart_daily_revenue AS
SELECT CAST(order_ts AS DATE) AS order_date,
       segment_at_order AS segment,
       count(DISTINCT order_id) AS orders,
       sum(revenue) AS revenue
FROM mart_order_lines
WHERE status <> 'cancelled'
GROUP BY ALL
ORDER BY order_date, segment
"""


def build_business_vault(con: duckdb.DuckDBPyConnection) -> None:
    """(Re)build all business-vault views, PIT table and marts. Safe to run repeatedly."""
    for name, body in CURRENT_VIEWS.items():
        con.execute(f"CREATE OR REPLACE VIEW {name} AS {body}")
    con.execute(PIT_CUSTOMER_SQL)
    con.execute(MART_ORDER_LINES_SQL)
    con.execute(MART_DAILY_REVENUE_SQL)


def customer_as_of(con: duckdb.DuckDBPyConnection, snapshot_date: str) -> list[tuple]:
    """Customer attributes as of a date, via the PIT table (plain equi-joins)."""
    return con.execute(
        """
        SELECT h.customer_id, s.city, s.segment
        FROM pit_customer p
        JOIN hub_customer h USING (customer_hk)
        LEFT JOIN sat_customer_crm s
               ON s.customer_hk = p.customer_hk AND s.load_dts = p.sat_customer_crm_ldts
        WHERE p.snapshot_date = CAST(? AS DATE)
        ORDER BY h.customer_id
        """,
        [snapshot_date],
    ).fetchall()
