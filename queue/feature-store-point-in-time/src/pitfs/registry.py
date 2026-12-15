"""Feature view definitions: the "registry" of the feature store.

A feature view is a named group of features for one entity, computed by a SQL
transformation over the source tables. Each output row is a *daily snapshot*:
the feature values as they were known at ``feature_ts``.

Contract for every view's SQL:
- it may read ``spine(customer_id, d)``: one row per customer per day since signup,
  plus the raw source tables (``orders``, ``tickets``, ``customers``);
- it must return ``<entity>``, ``feature_ts`` and exactly the declared features.

``feature_ts`` is the end of day ``d`` (``d + 1 day``, 00:00). A prediction made at
time ``t`` may only use snapshots with ``feature_ts <= t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass(frozen=True)
class FeatureView:
    name: str
    entity: str
    features: tuple[str, ...]
    ttl: timedelta
    sql: str
    description: str = ""

    @property
    def table(self) -> str:
        return f"fv_{self.name}"

    def qualified(self, feature: str) -> str:
        """Column name used in training sets, e.g. ``order_activity__orders_7d``."""
        return f"{self.name}__{feature}"


ORDER_ACTIVITY = FeatureView(
    name="order_activity",
    entity="customer_id",
    features=("orders_7d", "orders_30d", "spend_30d", "avg_basket_30d", "days_since_last_order"),
    ttl=timedelta(days=2),
    description="Rolling order counts and spend from the orders table.",
    sql="""
        WITH daily AS (
            SELECT customer_id, CAST(order_ts AS DATE) AS d, count(*) AS n, sum(amount) AS amt
            FROM orders GROUP BY ALL
        ),
        dense AS (
            SELECT s.customer_id, s.d, coalesce(daily.n, 0) AS n, coalesce(daily.amt, 0) AS amt
            FROM spine s LEFT JOIN daily USING (customer_id, d)
        )
        SELECT
            customer_id,
            CAST(d + INTERVAL 1 DAY AS TIMESTAMP) AS feature_ts,
            CAST(sum(n) OVER w7 AS INTEGER) AS orders_7d,
            CAST(sum(n) OVER w30 AS INTEGER) AS orders_30d,
            round(sum(amt) OVER w30, 2) AS spend_30d,
            round(sum(amt) OVER w30 / nullif(sum(n) OVER w30, 0), 2) AS avg_basket_30d,
            date_diff('day', max(CASE WHEN n > 0 THEN d END) OVER wall, d) AS days_since_last_order
        FROM dense
        WINDOW
            w7 AS (PARTITION BY customer_id ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW),
            w30 AS (PARTITION BY customer_id ORDER BY d ROWS BETWEEN 29 PRECEDING AND CURRENT ROW),
            wall AS (PARTITION BY customer_id ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """,
)

SUPPORT_ACTIVITY = FeatureView(
    name="support_activity",
    entity="customer_id",
    features=("tickets_7d", "tickets_30d"),
    ttl=timedelta(days=2),
    description="Support-ticket volume, a classic leading churn indicator.",
    sql="""
        WITH daily AS (
            SELECT customer_id, CAST(ticket_ts AS DATE) AS d, count(*) AS n FROM tickets GROUP BY ALL
        )
        SELECT
            s.customer_id,
            CAST(s.d + INTERVAL 1 DAY AS TIMESTAMP) AS feature_ts,
            CAST(sum(coalesce(daily.n, 0)) OVER (
                PARTITION BY s.customer_id ORDER BY s.d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS INTEGER) AS tickets_7d,
            CAST(sum(coalesce(daily.n, 0)) OVER (
                PARTITION BY s.customer_id ORDER BY s.d ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS INTEGER) AS tickets_30d
        FROM spine s LEFT JOIN daily USING (customer_id, d)
    """,
)

CUSTOMER_PROFILE = FeatureView(
    name="customer_profile",
    entity="customer_id",
    features=("tenure_days",),
    ttl=timedelta(days=30),
    description="Slow-moving customer attributes.",
    sql="""
        SELECT
            s.customer_id,
            CAST(s.d + INTERVAL 1 DAY AS TIMESTAMP) AS feature_ts,
            date_diff('day', CAST(c.signup_date AS DATE), s.d) AS tenure_days
        FROM spine s JOIN customers c USING (customer_id)
    """,
)

ALL_VIEWS: tuple[FeatureView, ...] = (ORDER_ACTIVITY, SUPPORT_ACTIVITY, CUSTOMER_PROFILE)


def get_view(name: str) -> FeatureView:
    for view in ALL_VIEWS:
        if view.name == name:
            return view
    raise KeyError(f"unknown feature view: {name!r}")
