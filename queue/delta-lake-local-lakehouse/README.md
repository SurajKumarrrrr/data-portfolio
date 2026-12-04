# delta-lake-local-lakehouse

A medallion lakehouse (bronze → silver → gold) on plain local disk, built with **delta-rs**. It shows idempotent ingestion, `MERGE` upserts that ignore late events, schema evolution, time travel, change data feed, and compaction/vacuum. No Spark and no cluster needed.

![CI](https://github.com/SurajKumarrrrr/delta-lake-local-lakehouse/actions/workflows/ci.yml/badge.svg)

> **Data note:** all order data is **synthetic**. It comes from a seeded generator (`lakehouse/generate.py`). Revenue figures and country splits below show what the pipeline does. They are not facts about any real shop.

## Problem

Order events land once a day as JSON Lines files, and they are messy in the usual ways:

- the same order shows up again and again as its status changes (`created → paid → shipped → returned`);
- at-least-once delivery creates exact duplicates;
- some events arrive **late** and carry an *older* status than the one we already store;
- some records are invalid (no customer, negative quantity, unknown status, non-numeric price), and a few lines are cut off and are not valid JSON;
- partway through the week the producer adds new fields (`coupon_code`, `discount_pct`).

The goal is a table of current orders that analysts can trust, plus business aggregates. On top of that, every run should be safe to re-run, and we should be able to answer "what did the table look like on day 1?".

## Approach

```mermaid
flowchart LR
    G[generate.py<br/>seeded daily JSONL] --> L[(landing/<br/>orders_YYYY-MM-DD.jsonl)]
    L -->|append raw lines<br/>skip if file already ingested| B[(bronze.orders_raw<br/>partitioned by _batch_date)]
    B -->|parse + validate| Q[(silver.orders_quarantine<br/>bad rows + reason)]
    B -->|dedupe latest per order<br/>MERGE when s.event_ts > t.event_ts<br/>merge_schema on new columns| S[(silver.orders<br/>change data feed on)]
    S -->|full rebuild| D[(gold.daily_revenue)]
    S -->|full rebuild| C[(gold.customer_summary)]
    S -.->|time travel / CDF / optimize + vacuum| M[maintenance.py]
```

| Layer | Table | Write pattern | Why |
|---|---|---|---|
| Bronze | `orders_raw` | append, partitioned by `_batch_date`, raw text + lineage columns | Never lose data. A silver bug can be fixed and replayed from here. |
| Silver | `orders` | `MERGE` on `order_id`, update only if the incoming `event_ts` is newer | One row per order with its latest status. Late or replayed events can't roll a row back. |
| Silver | `orders_quarantine` | append | Invalid rows stay visible and countable instead of disappearing without a trace. |
| Gold | `daily_revenue`, `customer_summary` | overwrite | Small aggregates. A full rebuild is simple and always consistent. |

Key details:

- **Idempotency.** Before appending, bronze checks whether the source file name is already in the table. Re-running a day is a no-op: no new rows and no new version.
- **Schema evolution.** If a batch brings columns silver doesn't have yet, the merge runs with `merge_schema=True`. Older rows get `NULL` in the new columns.
- **Accounting invariant** (tested): for every batch, `bronze_rows = malformed + invalid + in-batch duplicates + inserted + updated + skipped_stale`.

## Results

Output of `make run` (7 synthetic days, seed 42, ~2 s on a laptop):

| batch date | bronze rows | malformed | invalid | in-batch dupes | inserted | updated | stale (ignored) | silver rows | silver version | schema evolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2026-11-01 | 408 | 1 | 6 | 8 | 393 | 0 | 0 | 393 | 0 | |
| 2026-11-02 | 567 | 2 | 8 | 16 | 394 | 147 | 0 | 787 | 1 | |
| 2026-11-03 | 703 | 2 | 10 | 17 | 398 | 274 | 2 | 1,185 | 2 | |
| 2026-11-04 | 808 | 3 | 10 | 20 | 400 | 373 | 2 | 1,585 | 3 | |
| 2026-11-05 | 877 | 3 | 12 | 22 | 396 | 441 | 3 | 1,981 | 4 | ✅ `coupon_code`, `discount_pct` |
| 2026-11-06 | 980 | 3 | 14 | 21 | 397 | 538 | 7 | 2,378 | 5 | |
| 2026-11-07 | 1,036 | 4 | 15 | 24 | 398 | 590 | 5 | 2,776 | 6 | |

- **5,379 raw lines → 2,776 clean orders.** 93 rows went to quarantine: 23 non-positive quantity, 20 unknown status, 18 malformed JSON, 17 non-numeric price, 15 missing customer. 128 in-batch duplicates were collapsed, and 19 late events were correctly ignored by the `MERGE`.
- **Replaying day 1** was skipped (idempotent), and the table version did not change.
- **Time travel:** silver at version 0 has 393 orders, all `created`. The latest version has 1,089 `created`, 649 `paid`, 605 `shipped`, 409 `cancelled` and 24 `returned`. Order `O000001` was `created` after day 1 and is `cancelled` now.
- **Change data feed** since version 1: 2,383 inserts and 2,363 update pre/post image pairs. These match the `MERGE` metrics in the commit history exactly.
- **Maintenance:** the quarantine table went from 7 small files to 1 after `optimize.compact()`, and `vacuum` then deleted 7 unreferenced files. On silver, `vacuum` deleted the 6 files left behind by earlier `MERGE` rewrites.
- **Gold (synthetic):** 516,550.83 net revenue across 2,776 orders (433 cancelled/returned count as 0). Electronics is the largest category (~230.9k). DE is the largest country (207,826.92), because the generator gives DE more weight on purpose. 372 orders used a coupon after the schema change. 860 customers are in `customer_summary`.

Tests: `ruff check .` clean, **20 passed** in `pytest -q`.

## How to run

```bash
make install   # pip install -r requirements.txt  (deltalake, pyarrow, pandas)
make test      # pytest -q
make run       # python -m lakehouse.pipeline --days 7 --base-dir data
make clean     # remove ./data and caches
```

The run prints the table above and writes `data/run_summary.json`. You can inspect any table afterwards:

```python
from deltalake import DeltaTable
dt = DeltaTable("data/silver/orders")
dt.history()                                                     # commit log
DeltaTable("data/gold/daily_revenue").to_pyarrow_dataset().to_table().to_pandas()
```

## Project structure

```
lakehouse/
  config.py       paths of every table, shared constants, read helper
  generate.py     seeded generator for messy daily order events (synthetic)
  bronze.py       raw append-only ingestion, idempotency check, partition reads
  silver.py       parse/validate, quarantine, in-batch dedupe, MERGE with schema evolution
  gold.py         daily revenue + customer summary aggregates
  maintenance.py  time travel, history, change data feed, optimize + vacuum
  pipeline.py     end-to-end CLI run and summary
tests/            unit tests per layer + end-to-end invariants (all offline)
```

## What I'd do next

- Make gold **incremental**: read silver's change data feed since the last processed version (tracked with `transaction_version`) and recompute only the affected dates and customers.
- Replace the full-table idempotency lookup with Delta's application transaction IDs (`create_write_transaction`), so the check doesn't scan the table.
- Point `LakePaths` at S3/MinIO via `storage_options` and run the daily step from Airflow or Dagster.
- Add Z-ordering on `customer_id` and a data-quality gate (fail the run if quarantine > x %).
- Query the tables with DuckDB's `delta_scan` for ad-hoc SQL.

## Interview notes

- **Why keep raw text in bronze?** Parsing is where bugs live. If bronze holds the exact bytes plus lineage (`_source_file`, `_line_no`, `_ingested_at`), any silver logic can be changed and replayed without asking the source system for the data again.
- **Why `MERGE ... WHEN MATCHED AND s.event_ts > t.event_ts`?** Upserting on the key alone breaks with late-arriving events: a delayed `created` would overwrite a `shipped`. With the timestamp guard, the merge is order-independent and safe to replay. 19 stale events were ignored in the demo run.
- **Dedupe before the merge.** A `MERGE` where several source rows match one target row is ambiguous, so each batch is first reduced to the latest event per `order_id`.
- **Schema evolution is explicit.** Silver has a typed contract (required + optional fields). New optional fields are added with `merge_schema=True` only when they appear. Keys outside the contract are dropped at silver, but they stay in bronze, so promoting one later is just a contract change and a replay.
- **Vacuum vs. time travel trade-off.** `vacuum` with 0 h retention (demo only) frees storage but removes the files that older versions point to. In production I'd keep the 7-day default so readers and audits can still time-travel.
