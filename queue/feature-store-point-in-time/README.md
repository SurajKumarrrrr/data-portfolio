# feature-store-point-in-time

A small feature store that builds **leak-free training sets** with point-in-time joins (DuckDB `ASOF JOIN`), serves the same features from an **online store** (SQLite), and measures how much two common join bugs distort model evaluation.

![CI](https://github.com/SurajKumarrrrr/feature-store-point-in-time/actions/workflows/ci.yml/badge.svg)

## Problem

Most ML training sets are built by joining labels to features. If the join ignores *when* a feature value was known, the model trains on information from the future. Two common forms of this bug:

1. **Latest-snapshot join**: labels joined to a "current state" customer table.
2. **Same-day join**: `ON snapshot_date = event_date`. It looks correct, but a daily snapshot is computed at the *end* of the day, so a prediction made at 00:00 sees that whole day's activity.

On top of that, the features a model sees online have to match the ones it was trained on (no **training/serving skew**).

This project builds the parts that fix both problems, on the scale of a laptop, with tests:

- feature view registry (SQL transformations + TTL per view)
- an offline store with daily snapshots and a point-in-time join that respects TTL
- an online store that never rolls back in time, with a skew check against the offline store
- an experiment that measures what each join strategy does to a churn model

## Approach

```mermaid
flowchart LR
    G[Synthetic generator<br/>customers, orders, tickets] --> S[(DuckDB<br/>source tables + spine)]
    R[Registry<br/>FeatureView: SQL, TTL] --> M
    S --> M[Materialise<br/>daily snapshots]
    M --> O[(Offline store<br/>fv_* tables)]
    L[Labels<br/>churn in next 30 days] --> J{Join strategy}
    O --> J
    J -->|ASOF + TTL| PIT[Point-in-time<br/>training set]
    J -->|same day / latest| LEAK[Leaky<br/>training sets]
    PIT --> E[HistGradientBoosting<br/>time-based split]
    LEAK --> E
    O -->|latest row <= as_of| ON[(Online store<br/>SQLite)]
    ON --> SK[Skew check vs offline<br/>+ lookup latency]
```

**Data (synthetic).** `pitfs.data_gen` simulates 2,000 food-delivery customers over 365 days with a fixed seed. Each customer orders at a personal Poisson rate. Customers who churn order less and open more support tickets in their last 30 days. The churn date is hidden ground truth and never written to the source tables. **All numbers below come from this simulated data. They show how the method behaves, not facts about a real business.**

**Feature views** (`registry.py`), materialised as one snapshot per customer per day:

| View | Features | TTL |
|---|---|---|
| `order_activity` | orders_7d, orders_30d, spend_30d, avg_basket_30d, days_since_last_order | 2 days |
| `support_activity` | tickets_7d, tickets_30d | 2 days |
| `customer_profile` | tenure_days | 30 days |

Each snapshot carries `feature_ts` = end of the day it describes. Windowed aggregates are SQL window functions over a dense customer-day spine, so days without activity still produce a row.

**Point-in-time join** (`OfflineStore.get_historical_features`). For each label row `(customer, t)` it takes the newest snapshot with `feature_ts <= t` using a DuckDB `ASOF LEFT JOIN`, then sets the values to NULL if the snapshot is older than the view's TTL. Several views are chained in one query, and the input row order and extra columns (labels) are kept.

**Labels.** Every 7 days between day 120 and day 335, each active customer (ordered in the last 60 days, signed up at least 14 days earlier) gets the label "no order in the next 30 days".

**Experiment** (`training.leakage_experiment`). The same label rows are joined three ways. A `HistGradientBoostingClassifier` is trained on each. The split is by time: training cutoffs whose label window ends before day 280, test cutoffs from day 280 on. Each model is scored twice:
- **offline**: on a test set built with *its own* join (what the notebook would report)
- **production**: on point-in-time features (what an online store actually serves)

**Online store** (`online_store.py`). One SQLite row per `(view, entity)` holding a JSON payload. The upsert only overwrites when the incoming `feature_ts` is newer, so replaying an old materialisation can't roll the store back. Lookups apply the same TTL rule as the offline join.

## Results

From `make run` (seed 42, synthetic data):

- 2,000 customers, 38,545 orders, 3,818 tickets over 365 days
- 1,653,162 snapshot rows across 3 views, materialised in about 1.5 s
- 38,263 labelled rows across 31 weekly cutoffs, churn rate 29.3%. The point-in-time join for all three views took about 0.23 s.
- Train 25,568 rows / test 7,863 rows

| Training-set join | Rows using future data | Offline ROC-AUC | Offline PR-AUC | Production ROC-AUC | Production PR-AUC |
|---|---|---|---|---|---|
| point_in_time | 0 | 0.852 | 0.743 | 0.852 | 0.743 |
| same_day_join | 38,263 | 0.871 | 0.762 | 0.849 | 0.746 |
| latest_snapshot | 38,263 | 0.740 | 0.478 | 0.718 | 0.462 |

What this shows:

- **The same-day join flatters itself.** It reports ROC-AUC 0.871 offline, higher than the honest 0.852. On point-in-time features, which is what production serves, it drops to 0.849. The offline number overstates real performance by about 0.02 ROC-AUC. The audit catches this: every row uses a snapshot from after the prediction time.
- **The latest-snapshot join is just bad.** It repeats one end-of-year snapshot across all of a customer's cutoffs, so features and labels no longer line up in time. ROC-AUC falls to 0.740 offline and 0.718 in production. Leakage doesn't always inflate metrics; sometimes it just quietly ruins the model.
- **The point-in-time model's offline score equals its production score**, because training and serving use the same features.
- **Online/offline skew: 0 mismatches in 16,000 values** (2,000 customers × 8 features). This was checked after replaying materialisations out of order (a week ago → today → a week ago again).
- Online lookups for one customer across all 3 views: p50 0.028 ms, p95 0.044 ms over 1,000 lookups (local SQLite; varies by machine).

`reports/results.json` holds all metrics.

## How to run

```bash
make install    # pip install -e ".[dev]"
make test       # 24 tests
make run        # full demo -> reports/results.md + results.json, data/*.duckdb, data/online.sqlite
make online     # look up customers 1-3 in the online store
```

Or directly:

```bash
python -m pitfs demo --customers 5000 --seed 7 --out reports
python -m pitfs get-online 42 43 --now 2026-01-01T00:00:00 --views order_activity
```

`demo` exits with a non-zero code if the skew check finds any mismatch, so you can use it as a CI gate.

## Project structure

```
src/pitfs/
  data_gen.py       deterministic synthetic customers / orders / tickets
  registry.py       FeatureView definitions (SQL, TTL, entity)
  offline_store.py  DuckDB: sources, spine, materialisation, point-in-time / same-day / latest joins, audit
  online_store.py   SQLite online store: monotonic upserts, TTL-aware lookups
  training.py       churn labels, model training, leakage experiment
  pipeline.py       end-to-end demo, online/offline skew check, latency
  cli.py            `pitfs demo` and `pitfs get-online`
tests/              hand-computed fixtures for every join rule, TTL, online store, labels, end-to-end
```

## What I'd do next

- Incremental materialisation: compute only new days, using a look-back that matches the longest window (30 days), instead of recomputing all snapshots.
- Store `created_ts` next to `feature_ts` to model late-arriving data (a snapshot that is *about* day d but only *available* on day d+2).
- Swap SQLite for Redis and wrap lookups in a FastAPI endpoint, then load-test it.
- Write snapshots as partitioned Parquet so the offline store can live on S3. DuckDB can query it there directly.
- Compare the design with Feast: same concepts (entity, feature view, TTL, `get_historical_features`), far fewer moving parts.

## Interview notes

- **Why ASOF join instead of a range join?** ASOF picks "the latest row at or before t" per key in one pass over sorted data. A range join plus `row_number()` does the same but builds every candidate pair first. The TTL then becomes a simple age check on the matched row.
- **Where the time boundary sits matters.** Snapshots are stamped with the *end* of the day they describe, and the join uses `feature_ts <= event_ts`. A unit test checks that an order at 12:00 on day 2 is invisible to a prediction at 00:00 on day 2, and visible to the same-day join. That is the whole bug in one test.
- **Leakage doesn't always inflate metrics.** The same-day join inflated offline ROC-AUC (0.871 vs 0.849 in production). The latest-snapshot join made the model worse instead. That's why I audit rows (`feature_ts > event_ts`) rather than trusting a suspicious metric.
- **Training/serving skew is tested, not assumed.** Both stores apply the same TTL rule. The pipeline compares every online value with a point-in-time offline query at the same instant, and fails on any mismatch.
- **Idempotent and monotonic writes.** Re-materialising overwrites tables, and the online upsert has `WHERE excluded.feature_ts > feature_ts`. Backfills and retries are safe, the same principle as idempotent ETL loads.

## License

MIT © Suraj Kumar Ajampudi
