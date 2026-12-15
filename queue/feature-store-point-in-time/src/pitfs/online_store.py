"""Online store on SQLite: one row per (view, entity) holding the latest feature vector."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import datetime

import pandas as pd

from pitfs.offline_store import OfflineStore
from pitfs.registry import FeatureView

_SCHEMA = """
CREATE TABLE IF NOT EXISTS online_features (
    view        TEXT NOT NULL,
    entity_key  TEXT NOT NULL,
    feature_ts  TEXT NOT NULL,
    payload     TEXT NOT NULL,
    PRIMARY KEY (view, entity_key)
)
"""

# Only overwrite when the incoming snapshot is newer: replaying an old
# materialisation can never roll the online store back in time.
_UPSERT = """
INSERT INTO online_features (view, entity_key, feature_ts, payload) VALUES (?, ?, ?, ?)
ON CONFLICT (view, entity_key) DO UPDATE SET feature_ts = excluded.feature_ts, payload = excluded.payload
WHERE excluded.feature_ts > online_features.feature_ts
"""


def _json_value(value: object) -> object:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return None
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return value


class OnlineStore:
    def __init__(self, path: str = ":memory:") -> None:
        self.con = sqlite3.connect(path)
        self.con.execute(_SCHEMA)

    def close(self) -> None:
        self.con.close()

    def materialize(self, offline: OfflineStore, view: FeatureView, as_of: datetime) -> int:
        """Push the latest snapshot per entity (``feature_ts <= as_of``) into SQLite."""
        rows = offline.snapshot_rows(view, as_of)
        records = [
            (
                view.name,
                str(r[view.entity]),
                pd.Timestamp(r["feature_ts"]).isoformat(),
                json.dumps({f: _json_value(r[f]) for f in view.features}),
            )
            for r in rows.to_dict("records")
        ]
        with self.con:
            self.con.executemany(_UPSERT, records)
        return len(records)

    def get_online_features(
        self, entity_ids: Iterable[object], views: Sequence[FeatureView], now: datetime
    ) -> list[dict[str, object]]:
        """Return one flat feature dict per entity; stale (TTL-expired) or missing values are None."""
        ids = [str(i) for i in entity_ids]
        result: list[dict[str, object]] = [{"entity_key": i} for i in ids]
        placeholders = ",".join("?" * len(ids))
        for v in views:
            rows = self.con.execute(
                f"SELECT entity_key, feature_ts, payload FROM online_features "
                f"WHERE view = ? AND entity_key IN ({placeholders})",
                [v.name, *ids],
            ).fetchall()
            found = {k: (datetime.fromisoformat(ts), json.loads(p)) for k, ts, p in rows}
            for out in result:
                ts, payload = found.get(out["entity_key"], (None, {}))
                fresh = ts is not None and ts <= now and now - ts <= v.ttl
                out[v.qualified("feature_ts")] = ts if fresh else None
                for f in v.features:
                    out[v.qualified(f)] = payload.get(f) if fresh else None
        return result

    def count(self, view: FeatureView | None = None) -> int:
        if view is None:
            return self.con.execute("SELECT count(*) FROM online_features").fetchone()[0]
        return self.con.execute("SELECT count(*) FROM online_features WHERE view = ?", [view.name]).fetchone()[0]
