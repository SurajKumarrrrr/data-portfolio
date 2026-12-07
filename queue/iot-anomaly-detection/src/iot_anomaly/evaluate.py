"""Point-level and event-level evaluation.

Point-level precision/recall is the textbook metric but it is misleading for maintenance:
a 10-hour bearing drift is one incident, and catching it after 2 hours is a success even if
80% of its readings were never flagged. Operations teams care about

* **event recall** - share of incidents that raised at least one alert,
* **detection delay** - time from incident start to the first alert,
* **false alarms per machine-day** - alerts that do not overlap any incident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def point_metrics(y_true: pd.Series, flags: pd.Series, scores: pd.Series) -> dict[str, float]:
    """Precision, recall, F1 on individual readings plus threshold-free PR-AUC."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true.astype(int), flags.astype(int), average="binary", zero_division=0
    )
    return {
        "point_precision": float(p),
        "point_recall": float(r),
        "point_f1": float(f),
        "pr_auc": float(average_precision_score(y_true.astype(int), scores)),
    }


def group_alerts(df: pd.DataFrame, flags: pd.Series, max_gap: pd.Timedelta) -> pd.DataFrame:
    """Merge flagged readings into alerts per machine.

    Consecutive flags closer than ``max_gap`` belong to the same alert (an operator would
    not want a new page every five minutes for the same problem).
    """
    hits = df.loc[flags.to_numpy(), ["machine_id", "timestamp"]].sort_values(
        ["machine_id", "timestamp"]
    )
    if hits.empty:
        return pd.DataFrame(columns=["machine_id", "start", "end", "n_readings"])
    new_alert = (hits["machine_id"] != hits["machine_id"].shift()) | (
        hits["timestamp"].diff() > max_gap
    )
    hits = hits.assign(alert_id=new_alert.cumsum())
    return (
        hits.groupby("alert_id")
        .agg(
            machine_id=("machine_id", "first"),
            start=("timestamp", "min"),
            end=("timestamp", "max"),
            n_readings=("timestamp", "size"),
        )
        .reset_index(drop=True)
    )


def _overlaps(a_start, a_end, b_start, b_end) -> bool:
    return a_start <= b_end and b_start <= a_end


def event_metrics(
    events: pd.DataFrame,
    alerts: pd.DataFrame,
    machine_days: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Event recall, detection delay and false-alarm rate.

    Returns the summary dict and a per-event table with ``detected`` and ``delay_min``.
    """
    rows = []
    for ev in events.itertuples(index=False):
        mine = alerts[alerts["machine_id"] == ev.machine_id]
        hit = mine[(mine["start"] <= ev.end) & (mine["end"] >= ev.start)]
        if hit.empty:
            rows.append({**ev._asdict(), "detected": False, "delay_min": np.nan})
            continue
        first = max(hit["start"].min(), ev.start)
        delay = (first - ev.start).total_seconds() / 60
        rows.append({**ev._asdict(), "detected": True, "delay_min": delay})
    per_event = pd.DataFrame(rows)

    false_alerts = 0
    for al in alerts.itertuples(index=False):
        mine = events[events["machine_id"] == al.machine_id]
        if not any(_overlaps(al.start, al.end, e.start, e.end) for e in mine.itertuples()):
            false_alerts += 1

    detected = per_event["detected"] if not per_event.empty else pd.Series(dtype=bool)
    summary = {
        "events": int(len(per_event)),
        "event_recall": float(detected.mean()) if len(detected) else float("nan"),
        "median_delay_min": float(per_event["delay_min"].median()) if detected.any() else np.nan,
        "alerts": int(len(alerts)),
        "false_alerts": int(false_alerts),
        "false_alerts_per_machine_day": float(false_alerts / machine_days),
        "alert_precision": (
            float((len(alerts) - false_alerts) / len(alerts)) if len(alerts) else 0.0
        ),
    }
    return summary, per_event


def recall_by_type(per_event: pd.DataFrame) -> pd.Series:
    """Event recall broken down by anomaly type."""
    return per_event.groupby("anomaly_type")["detected"].mean()
