"""Analytics queries on top of the CDC sink (current state + changelog)."""

from __future__ import annotations

import duckdb

CHANGES_BY_OP = """
SELECT table_name, op, count(*) AS changes
FROM cdc.changelog GROUP BY ALL ORDER BY table_name, op
"""

# Current state: what the business sees right now.
ORDERS_BY_STATUS = """
SELECT status, count(*) AS orders, sum(amount_eur) AS amount_eur
FROM mirror.orders GROUP BY status ORDER BY orders DESC
"""

# History: only possible with the changelog - average hours from order creation to each status.
STATUS_LEAD_TIMES = """
WITH events AS (
    SELECT CAST(key ->> 'order_id' AS BIGINT) AS order_id,
           row ->> 'status' AS status,
           CAST(row ->> 'updated_at' AS TIMESTAMPTZ) AS event_at,
           CAST(row ->> 'created_at' AS TIMESTAMPTZ) AS created_at
    FROM cdc.changelog
    WHERE table_name = 'orders' AND op IN ('insert', 'update')
), first_reached AS (
    SELECT order_id, status, min(event_at) AS event_at, any_value(created_at) AS created_at
    FROM events GROUP BY ALL
)
SELECT status, count(*) AS orders,
       round(avg(epoch(event_at - created_at)) / 3600, 1) AS avg_hours_since_created
FROM first_reached WHERE status <> 'pending'
GROUP BY status ORDER BY avg_hours_since_created
"""

# Deleted rows are gone from the mirror but still visible in the changelog.
HARD_DELETES = """
SELECT count(*) AS deleted_orders FROM cdc.changelog WHERE table_name = 'orders' AND op = 'delete'
"""

CHANNEL_MIX = """
SELECT coalesce(sales_channel, '(before column existed)') AS sales_channel, count(*) AS orders
FROM mirror.orders GROUP BY ALL ORDER BY orders DESC
"""


def run_report(con: duckdb.DuckDBPyConnection) -> dict[str, list[tuple]]:
    return {
        "changes_by_op": con.execute(CHANGES_BY_OP).fetchall(),
        "orders_by_status": con.execute(ORDERS_BY_STATUS).fetchall(),
        "status_lead_times": con.execute(STATUS_LEAD_TIMES).fetchall(),
        "hard_deletes": con.execute(HARD_DELETES).fetchall(),
        "channel_mix": con.execute(CHANNEL_MIX).fetchall(),
    }


def format_report(report: dict[str, list[tuple]]) -> str:
    lines: list[str] = []
    for name, rows in report.items():
        lines.append(f"\n## {name}")
        for row in rows:
            lines.append("  " + " | ".join(str(v) for v in row))
    return "\n".join(lines)
