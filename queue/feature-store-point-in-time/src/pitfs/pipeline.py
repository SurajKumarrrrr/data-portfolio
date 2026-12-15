"""End-to-end demo: generate -> materialise -> training sets -> leakage experiment -> online serving."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from pitfs.data_gen import generate
from pitfs.offline_store import OfflineStore, audit_point_in_time
from pitfs.online_store import OnlineStore
from pitfs.registry import ALL_VIEWS, FeatureView
from pitfs.training import LABEL, build_label_df, leakage_experiment, weekly_cutoffs


def _same(a: object, b: object) -> bool:
    a_missing = a is None or (isinstance(a, float) and math.isnan(a))
    b_missing = b is None or (isinstance(b, float) and math.isnan(b))
    if a_missing or b_missing:
        return a_missing and b_missing
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def online_offline_skew(
    offline: OfflineStore, online: OnlineStore, entity_ids: Sequence[int], views: Sequence[FeatureView], now: datetime
) -> dict[str, int]:
    """Compare online lookups with a point-in-time offline query at the same instant."""
    entity_df = pd.DataFrame({"customer_id": list(entity_ids), "event_ts": pd.Timestamp(now)})
    off = offline.get_historical_features(entity_df, views)
    on = online.get_online_features(entity_ids, views, now)
    cols = [v.qualified(f) for v in views for f in v.features]
    mismatches = sum(
        not _same(None if pd.isna(off_row[c]) else off_row[c], on_row[c])
        for off_row, on_row in zip(off.to_dict("records"), on, strict=True)
        for c in cols
    )
    return {"entities": len(entity_ids), "values_compared": len(entity_ids) * len(cols), "mismatches": mismatches}


def lookup_latency_ms(online: OnlineStore, ids: Sequence[int], views: Sequence[FeatureView], now: datetime) -> dict:
    timings = []
    for i in ids:
        t0 = time.perf_counter()
        online.get_online_features([i], views, now)
        timings.append((time.perf_counter() - t0) * 1000)
    timings.sort()
    return {
        "lookups": len(timings),
        "p50_ms": round(statistics.median(timings), 3),
        "p95_ms": round(timings[int(0.95 * (len(timings) - 1))], 3),
    }


def run_demo(
    out_dir: Path,
    offline_path: str = ":memory:",
    online_path: str = ":memory:",
    n_customers: int = 2000,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (offline_path, online_path):
        if p != ":memory:":
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            Path(p).unlink(missing_ok=True)

    data = generate(n_customers=n_customers, seed=seed)
    start = datetime.combine(data.start, datetime.min.time())
    end = data.end_ts
    views = list(ALL_VIEWS)

    offline = OfflineStore(offline_path)
    offline.load_sources(data)
    t0 = time.perf_counter()
    snapshot_rows = {v.name: offline.materialize(v) for v in views}
    materialize_s = time.perf_counter() - t0

    horizon = 30
    labels = build_label_df(offline, weekly_cutoffs(start + timedelta(days=120), end - timedelta(days=horizon)))
    t0 = time.perf_counter()
    pit = offline.get_historical_features(labels, views)
    pit_join_s = time.perf_counter() - t0
    training_sets = {
        "point_in_time": pit,
        "same_day_join": offline.get_same_day_features(labels, views),
        "latest_snapshot": offline.get_latest_features(labels, views),
    }

    split_ts = start + timedelta(days=280)
    experiment = leakage_experiment(training_sets, views, split_ts, horizon_days=horizon)

    online = OnlineStore(online_path)
    # Replay: materialise a week ago, then today, then the stale run again -> store must end on "today".
    for as_of in (end - timedelta(days=7), end, end - timedelta(days=7)):
        for v in views:
            online.materialize(offline, v, as_of)
    ids = data.customers["customer_id"].tolist()
    skew = online_offline_skew(offline, online, ids, views, end)
    latency = lookup_latency_ms(online, ids[:1000], views, end)

    results = {
        "dataset": {
            "synthetic": True,
            "seed": seed,
            "customers": len(data.customers),
            "orders": len(data.orders),
            "tickets": len(data.tickets),
            "days": data.n_days,
        },
        "materialization": {"snapshot_rows": snapshot_rows, "seconds": round(materialize_s, 2)},
        "training_set": {
            "rows": len(labels),
            "cutoffs": int(labels["event_ts"].nunique()),
            "churn_rate": round(float(labels[LABEL].mean()), 4),
            "pit_join_seconds": round(pit_join_s, 3),
        },
        "leakage_audit_rows_from_future": {name: audit_point_in_time(df, views) for name, df in training_sets.items()},
        "model": experiment,
        "online": {"rows": online.count(), "skew": skew, "latency": latency},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (out_dir / "results.md").write_text(render_markdown(results))
    offline.close()
    online.close()
    return results


def render_markdown(r: dict) -> str:
    m = r["model"]
    lines = [
        "# Feature store demo results (synthetic data)",
        "",
        f"- Customers: {r['dataset']['customers']:,}, orders: {r['dataset']['orders']:,}, "
        f"tickets: {r['dataset']['tickets']:,} over {r['dataset']['days']} days",
        f"- Snapshot rows: {sum(r['materialization']['snapshot_rows'].values()):,} "
        f"(materialised in {r['materialization']['seconds']} s)",
        f"- Training rows: {r['training_set']['rows']:,} across {r['training_set']['cutoffs']} weekly cutoffs, "
        f"churn rate {r['training_set']['churn_rate']:.1%}; PIT join took {r['training_set']['pit_join_seconds']} s",
        "",
        f"Test set: {m['sizes']['test_rows']:,} rows (train {m['sizes']['train_rows']:,}).",
        "",
        "| Training-set join | Rows using future data | Offline ROC-AUC | Offline PR-AUC "
        "| Production ROC-AUC | Production PR-AUC |",
        "|---|---|---|---|---|---|",
    ]
    audit = r["leakage_audit_rows_from_future"]
    for name, s in m["strategies"].items():
        leaked = max(audit[name].values())
        lines.append(
            f"| {name} | {leaked:,} | {s['offline']['roc_auc']:.3f} | {s['offline']['pr_auc']:.3f} "
            f"| {s['production']['roc_auc']:.3f} | {s['production']['pr_auc']:.3f} |"
        )
    skew = r["online"]["skew"]
    lat = r["online"]["latency"]
    lines += [
        "",
        "Offline = scored on a test set built with the same join; production = scored on point-in-time features.",
        "",
        f"Online/offline skew: {skew['mismatches']} mismatches in {skew['values_compared']:,} values. "
        f"Online lookup p50 {lat['p50_ms']} ms, p95 {lat['p95_ms']} ms ({lat['lookups']} lookups).",
        "",
    ]
    return "\n".join(lines)
