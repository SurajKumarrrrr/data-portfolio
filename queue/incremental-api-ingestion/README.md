# incremental-api-ingestion

Incremental ingestion from a paginated REST API into DuckDB, with **watermarks + lookback**, **keyset pagination**, **retries with backoff / `Retry-After`**, and **crash-safe resume** from a per-page checkpoint.

[![CI](https://github.com/SurajKumarrrrr/incremental-api-ingestion/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/incremental-api-ingestion/actions/workflows/ci.yml)

## Problem

Most data teams pull data from SaaS APIs (shop systems, CRMs, ticketing tools). Re-downloading everything every hour is slow, expensive and hits rate limits, so you load only *what changed*. That is harder than it sounds:

- APIs fail on and off (5xx) and throttle you (429).
- A job can die halfway through, and restarting from zero wastes time and quota.
- Records can show up **late**: a row becomes visible with an `updated_at` that is *older* than the watermark you already stored. A naive `updated_since=<watermark>` misses it for good.
- Re-processing must not create duplicates or overwrite newer data with older versions.

## Approach

```mermaid
flowchart LR
    S[(state.json<br/>watermark + checkpoint)] -->|since = watermark - lookback| P[run_incremental]
    P -->|GET /orders?updated_since&cursor| C[ApiClient<br/>retries · backoff · Retry-After]
    C --> A[REST API<br/>keyset pagination]
    A -->|page| P
    P -->|upsert page in 1 transaction| D[(DuckDB<br/>orders + ingestion_runs)]
    P -->|after each page: cursor, max_seen| S
    D --> R[reconcile vs source]
```

| Concern | How it's handled |
|---|---|
| Change detection | `updated_since = watermark − lookback` (default 15 min). The watermark is the **max `updated_at` actually received**, never the client's clock, and it only moves forward once a run completes. |
| Pagination | Opaque cursor encoding `(updated_at, id)`. Keyset pagination means no skipped or repeated rows when data changes between pages (offset pagination gets this wrong), and the `id` tie-breaker handles many rows sharing one timestamp. |
| Transient errors | Retries on 429/5xx/transport errors, with exponential backoff and full jitter. A server `Retry-After` wins over the computed backoff. 4xx errors fail fast. The number of attempts is capped. |
| Crashes | After each page is committed to DuckDB, the cursor and running `max_seen` are checkpointed. The next run sees `in_progress` and resumes from that cursor. |
| Idempotency | `INSERT … ON CONFLICT (id) DO UPDATE … WHERE excluded.updated_at > orders.updated_at`. Replayed pages and overlap from the lookback are no-ops, and an older version can never overwrite a newer one. Together this gives at-least-once delivery with effectively-once results. |
| State durability | State JSON is written to a temp file, `fsync`ed, then `os.replace`d (atomic), so a crash can't leave a half-written file. |
| Auditability | Every run writes a row to `ingestion_runs` (mode, since, new watermark, pages, inserted/updated/unchanged, retries). |

The source is a **deterministic fake API** (`FakeOrdersAPI`, seeded). It serves cursor-paginated orders and injects 503s, 429s (with `Retry-After`) and late-arriving records. The same handler runs in-process via `httpx.MockTransport` (demo and tests) or as a real HTTP server (`python -m ingest.server`).

## Results

> All data is **synthetic** and produced by the seeded fake API. The numbers show how the pipeline behaves under controlled failure injection. They are not measurements of any real system.

Scenario (`make run`): 5,000 initial orders, then 8 hourly cycles in which the source creates 250 orders and updates 400. The API fails ~8% of requests with 503 and ~4% with 429. 5% of change events arrive up to 10 minutes late. Run 4 is killed after committing 2 pages and then restarted.

```
run  mode         pages  fetched  inserted  updated  unchanged  retries
  0  full            25     5000      5000        0          0        5
  1  incremental      4      653       250      400          3        0
  2  incremental      4      794       250      400        144        1
  3  incremental      4      791       250      400        141        1
  4  resumed          2      397       150      247          0        0
  5  incremental      5      805       250      400        155        1
  6  incremental      4      790       250      400        140        1
  7  incremental      5      806       250      400        156        2
  8  incremental      5      808       250      400        158        2
```

- **Final reconciliation vs source of truth (lookback 15 min): 7,000 / 7,000 rows, 0 missing, 0 stale, 0 extra.**
- **The same scenario with `lookback = 0`: 5 rows missing and 8 rows stale.** These are the late arrivals (260 late events in the source) that slipped behind the watermark.
- The lookback costs 6.4% more records fetched (10,844 vs 10,192). About 15% of rows fetched in incremental runs were overlap that the upsert ignored (`unchanged`).
- **Resilience:** 73 API requests, 13 injected errors, 13 retries, 0 failed runs. Backoff waits added up to 5.3 s. The demo records these waits instead of actually sleeping.
- **Crash/resume:** run 4 died after 2 committed pages. The resumed run reused the same `run_id`, started at the checkpointed cursor and fetched only the remaining 2 pages (397 rows).
- **Transfer volume:** 10,844 records loaded incrementally, against 54,000 for an hourly full reload (5.0x more).

## How to run

```bash
make install        # pip install -r requirements.txt  (Python 3.11+)
make test           # 32 pytest tests, offline
make run            # offline demo above; writes data/report.json + DuckDB files

# Against a real HTTP endpoint:
make serve                                                   # terminal 1: fake API on :8000
PYTHONPATH=src python -m ingest.cli --base-url http://127.0.0.1:8000 \
    --db data/orders.duckdb --state data/state.json         # terminal 2: run repeatedly
```

## Project structure

```
src/ingest/
  source_api.py   # deterministic fake REST API: keyset cursors, 429/503, late arrivals
  http_client.py  # ApiClient: retry policy, full-jitter backoff, Retry-After, stats
  pagination.py   # cursor iterator with loop / runaway protection
  state.py        # PipelineState + Checkpoint, atomic JSON StateStore
  sink.py         # DuckDB schema, idempotent page upsert, run audit table
  pipeline.py     # run_incremental(): watermark, lookback, checkpoint, resume
  reconcile.py    # missing / stale / extra rows vs source of truth
  demo.py         # end-to-end scenario + lookback and full-reload comparison
  server.py       # serves the fake API over HTTP
  cli.py          # one ingestion run against any compatible endpoint
tests/            # unit + integration tests (incl. a real HTTP server round trip)
```

## What I'd do next

- Store the checkpoint **in the same DuckDB transaction** as the page upsert. Sink and state would then commit atomically and replays would disappear entirely (today a crash between the two causes one harmless replay).
- Handle **hard deletes**, which `updated_since` can't see: use a tombstone endpoint, or run a periodic id-only reconciliation sweep.
- Make the source configurable (endpoint, cursor style, field mapping) so one runner can serve several APIs, and support OAuth token refresh.
- Run on a schedule with Airflow/Dagster and push `ingestion_runs` metrics (lag, retries, volume) to alerting.
- Use a client-side token-bucket rate limiter so the job stays under quota instead of only reacting to 429s.

## Interview notes

- **Why lookback instead of trusting the watermark?** Because `updated_at` is stamped by the source, and late commits or replication lag can land rows *behind* it. The demo shows this: with `lookback=0` the job silently loses 13 row versions. With a 15-minute overlap the table matches the source exactly, at the cost of ~6% extra transfer. The overlap is safe because the upsert is idempotent.
- **Why keyset (cursor) pagination?** Offset pagination skips or repeats rows when the data changes during the scan. Ordering by `(updated_at, id)` with a cursor is stable and gives you a natural resume point.
- **Order of commit vs checkpoint:** sink first, then state. In the worst case a page gets processed twice, never zero times. The `WHERE excluded.updated_at > orders.updated_at` guard makes duplicates harmless and prevents an old version from overwriting a newer one.
- **Retries:** only for retryable failures (429/5xx/network), with capped attempts, full jitter to avoid thundering herds, and the server's `Retry-After` respected. A 401 or 400 should fail loudly instead.
- **Testability:** time (`sleep`), randomness (seeded RNGs) and the network (`httpx.MockTransport`) are all injected, so the full scenario, crash included, runs deterministically in CI in seconds.
