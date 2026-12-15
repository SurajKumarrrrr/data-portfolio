"""Churn labels, training-set construction and the leakage experiment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from pitfs.offline_store import OfflineStore
from pitfs.registry import FeatureView

LABEL = "churned_30d"


def weekly_cutoffs(first: datetime, last: datetime) -> list[datetime]:
    out, t = [], first
    while t <= last:
        out.append(t)
        t += timedelta(days=7)
    return out


def build_label_df(
    store: OfflineStore,
    cutoffs: Sequence[datetime],
    horizon_days: int = 30,
    min_tenure_days: int = 14,
    active_window_days: int = 60,
) -> pd.DataFrame:
    """One row per (active customer, cutoff); label = no order in the next ``horizon_days``.

    "Active" means at least one order in the ``active_window_days`` before the cutoff,
    so we predict churn among customers who are still around.
    """
    cut = pd.DataFrame({"event_ts": pd.to_datetime(list(cutoffs))})
    store.con.register("__cutoffs", cut)
    try:
        return store.con.execute(
            f"""
            WITH cand AS (
                SELECT c.customer_id, k.event_ts
                FROM customers c CROSS JOIN __cutoffs k
                WHERE c.signup_date <= k.event_ts - INTERVAL {min_tenure_days} DAY
            ),
            stats AS (
                SELECT cand.customer_id, cand.event_ts,
                       count(o.order_id) FILTER (WHERE o.order_ts <= cand.event_ts) AS recent_orders,
                       count(o.order_id) FILTER (WHERE o.order_ts > cand.event_ts) AS future_orders
                FROM cand
                LEFT JOIN orders o
                  ON o.customer_id = cand.customer_id
                 AND o.order_ts > cand.event_ts - INTERVAL {active_window_days} DAY
                 AND o.order_ts <= cand.event_ts + INTERVAL {horizon_days} DAY
                GROUP BY ALL
            )
            SELECT customer_id, event_ts, CAST(future_orders = 0 AS INTEGER) AS {LABEL}
            FROM stats WHERE recent_orders > 0
            ORDER BY event_ts, customer_id
            """
        ).df()
    finally:
        store.con.unregister("__cutoffs")


def feature_columns(views: Sequence[FeatureView]) -> list[str]:
    return [v.qualified(f) for v in views for f in v.features]


def _xy(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return df[cols].astype(float).to_numpy(), df[LABEL].to_numpy()


@dataclass(frozen=True)
class Scores:
    roc_auc: float
    pr_auc: float

    def as_dict(self) -> dict[str, float]:
        return {"roc_auc": round(self.roc_auc, 4), "pr_auc": round(self.pr_auc, 4)}


def fit_model(train: pd.DataFrame, cols: list[str], seed: int = 0) -> HistGradientBoostingClassifier:
    x, y = _xy(train, cols)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    return model.fit(x, y)


def score(model: HistGradientBoostingClassifier, test: pd.DataFrame, cols: list[str]) -> Scores:
    x, y = _xy(test, cols)
    p = model.predict_proba(x)[:, 1]
    return Scores(float(roc_auc_score(y, p)), float(average_precision_score(y, p)))


def leakage_experiment(
    training_sets: dict[str, pd.DataFrame],
    views: Sequence[FeatureView],
    split_ts: datetime,
    horizon_days: int = 30,
    reference: str = "point_in_time",
) -> dict[str, dict]:
    """Train one model per join strategy and score it twice.

    All training sets share the same label rows (same order), only the feature
    join differs. Time-based split: train on cutoffs whose label window ends before
    ``split_ts``, test on cutoffs at or after it.

    - ``offline``: scored on a test set built with the *same* join (what the notebook reports)
    - ``production``: scored on point-in-time features, which is what an online store
      serves at prediction time
    """
    pit = training_sets[reference]
    cols = feature_columns(views)
    train_mask = pit["event_ts"] + pd.Timedelta(days=horizon_days) <= split_ts
    test_mask = pit["event_ts"] >= split_ts

    strategies: dict[str, dict[str, dict[str, float]]] = {}
    for name, df in training_sets.items():
        if not df[LABEL].equals(pit[LABEL]):
            raise ValueError(f"training set {name!r} is not aligned with {reference!r}")
        model = fit_model(df[train_mask], cols)
        strategies[name] = {
            "offline": score(model, df[test_mask], cols).as_dict(),
            "production": score(model, pit[test_mask], cols).as_dict(),
        }
    return {
        "strategies": strategies,
        "sizes": {
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "train_churn_rate": round(float(pit.loc[train_mask, LABEL].mean()), 4),
            "test_churn_rate": round(float(pit.loc[test_mask, LABEL].mean()), 4),
        },
    }
