"""Offline store on DuckDB: materialised feature snapshots + point-in-time joins."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import duckdb
import pandas as pd

from pitfs.data_gen import SyntheticData
from pitfs.registry import FeatureView

ROW_ID = "__row_id"


class OfflineStore:
    """Holds source tables and one snapshot table per feature view."""

    def __init__(self, path: str = ":memory:") -> None:
        self.con = duckdb.connect(path)

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------------ ingest
    def load_sources(self, data: SyntheticData) -> None:
        """Load raw source tables and build the customer-day spine."""
        for name, frame in (("customers", data.customers), ("orders", data.orders), ("tickets", data.tickets)):
            self.con.register("__src", frame)
            self.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM __src")
            self.con.unregister("__src")
        last_day = (data.end_ts - pd.Timedelta(days=1)).date()
        self.con.execute(
            """
            CREATE OR REPLACE TABLE spine AS
            SELECT c.customer_id, CAST(cal.d AS DATE) AS d
            FROM customers c
            JOIN (SELECT unnest(generate_series(?::DATE, ?::DATE, INTERVAL 1 DAY)) AS d) cal
              ON cal.d >= CAST(c.signup_date AS DATE)
            """,
            [data.start, last_day],
        )

    # ------------------------------------------------------------ materialise
    def materialize(self, view: FeatureView) -> int:
        """(Re)compute all daily snapshots of a view. Idempotent. Returns row count."""
        cols = ", ".join([view.entity, "feature_ts", *view.features])
        self.con.execute(f"CREATE OR REPLACE TABLE {view.table} AS SELECT {cols} FROM ({view.sql})")
        self.con.execute(f"CREATE INDEX IF NOT EXISTS idx_{view.name} ON {view.table} ({view.entity}, feature_ts)")
        return self.con.execute(f"SELECT count(*) FROM {view.table}").fetchall()[0][0]

    def snapshot_rows(self, view: FeatureView, as_of: datetime) -> pd.DataFrame:
        """Latest snapshot per entity with ``feature_ts <= as_of`` (used by the online materialiser)."""
        return self.con.execute(
            f"""
            SELECT * FROM {view.table}
            WHERE feature_ts <= ?
            QUALIFY row_number() OVER (PARTITION BY {view.entity} ORDER BY feature_ts DESC) = 1
            """,
            [as_of],
        ).df()

    # ------------------------------------------------------------- retrieval
    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        views: Sequence[FeatureView],
        timestamp_col: str = "event_ts",
    ) -> pd.DataFrame:
        """Point-in-time correct join.

        For every row (entity, t) pick the newest snapshot with ``feature_ts <= t``
        (DuckDB ASOF join) and drop it if it is older than the view's TTL.
        """
        selects, joins = [], []
        for i, v in enumerate(views):
            alias = f"f{i}"
            ttl_s = int(v.ttl.total_seconds())
            fresh = f"{alias}.feature_ts IS NOT NULL AND e.{timestamp_col} - {alias}.feature_ts <= to_seconds({ttl_s})"
            selects.append(f"CASE WHEN {fresh} THEN {alias}.feature_ts END AS {v.qualified('feature_ts')}")
            selects += [f"CASE WHEN {fresh} THEN {alias}.{f} END AS {v.qualified(f)}" for f in v.features]
            joins.append(
                f"ASOF LEFT JOIN {v.table} {alias} "
                f"ON e.{v.entity} = {alias}.{v.entity} AND e.{timestamp_col} >= {alias}.feature_ts"
            )
        return self._run_join(entity_df, selects, joins)

    def get_same_day_features(
        self,
        entity_df: pd.DataFrame,
        views: Sequence[FeatureView],
        timestamp_col: str = "event_ts",
    ) -> pd.DataFrame:
        """The *subtly leaky* join: match the snapshot whose calendar date equals the event date.

        Looks harmless (``ON snapshot_date = event_date``), but the snapshot for day d
        is computed at the *end* of day d, so a prediction at 00:00 on day d sees that
        whole day's activity. Included to measure the damage of an off-by-one join.
        """
        selects, joins = [], []
        for i, v in enumerate(views):
            alias = f"f{i}"
            selects.append(f"{alias}.feature_ts AS {v.qualified('feature_ts')}")
            selects += [f"{alias}.{f} AS {v.qualified(f)}" for f in v.features]
            joins.append(
                f"LEFT JOIN {v.table} {alias} ON e.{v.entity} = {alias}.{v.entity} "
                f"AND CAST({alias}.feature_ts - INTERVAL 1 DAY AS DATE) = CAST(e.{timestamp_col} AS DATE)"
            )
        return self._run_join(entity_df, selects, joins)

    def get_latest_features(self, entity_df: pd.DataFrame, views: Sequence[FeatureView]) -> pd.DataFrame:
        """The *leaky* join: attach each entity's most recent snapshot, ignoring the event time.

        This is what happens when a training set is built by joining labels to a
        "current state" customer table. Included to measure the damage.
        """
        selects, joins = [], []
        for i, v in enumerate(views):
            alias = f"f{i}"
            latest = (
                f"(SELECT * FROM {v.table} "
                f"QUALIFY row_number() OVER (PARTITION BY {v.entity} ORDER BY feature_ts DESC) = 1)"
            )
            selects.append(f"{alias}.feature_ts AS {v.qualified('feature_ts')}")
            selects += [f"{alias}.{f} AS {v.qualified(f)}" for f in v.features]
            joins.append(f"LEFT JOIN {latest} {alias} ON e.{v.entity} = {alias}.{v.entity}")
        return self._run_join(entity_df, selects, joins)

    def _run_join(self, entity_df: pd.DataFrame, selects: list[str], joins: list[str]) -> pd.DataFrame:
        entities = entity_df.reset_index(drop=True).assign(**{ROW_ID: range(len(entity_df))})
        self.con.register("__entities", entities)
        try:
            sql = (
                f"SELECT e.*, {', '.join(selects)} FROM __entities e "
                + " ".join(joins)
                + f" ORDER BY e.{ROW_ID}"
            )
            out = self.con.execute(sql).df()
        finally:
            self.con.unregister("__entities")
        return out.drop(columns=[ROW_ID])


def audit_point_in_time(
    df: pd.DataFrame, views: Sequence[FeatureView], timestamp_col: str = "event_ts"
) -> dict[str, int]:
    """Count rows per view whose features were observed *after* the event time (= leakage)."""
    return {
        v.name: int((df[v.qualified("feature_ts")] > df[timestamp_col]).sum())
        for v in views
    }
