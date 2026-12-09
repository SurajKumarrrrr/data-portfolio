# postgres-cdc-pipeline

**Change data capture from PostgreSQL into a DuckDB analytics table — built on native logical replication (`pgoutput`), with a hand-written protocol decoder, exactly-once apply and row-level reconciliation.**

[![CI](https://github.com/SurajKumarrrrr/postgres-cdc-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/postgres-cdc-pipeline/actions/workflows/ci.yml)

## Problem

Analytics teams want fresh copies of operational tables, but nightly `SELECT *` dumps are slow, put load on the
production database, miss hard deletes and lose history (an order that went `pending → paid → cancelled` just
looks `cancelled`). Change data capture (CDC) reads the database's write-ahead log instead: every committed
insert, update and delete arrives in commit order, with almost no load on the source.

This project implements that path end to end without Debezium/Kafka, so every moving part is visible:
replication slot, publication, binary protocol decoding, idempotent apply, checkpointing, schema drift and
reconciliation.

## Approach

```mermaid
flowchart LR
    W[workload.py<br/>synthetic web-shop OLTP] -->|INSERT / UPDATE / DELETE / ALTER| PG[(PostgreSQL 16<br/>wal_level=logical)]
    PG -->|publication analytics_pub<br/>slot analytics_slot| P[source.py<br/>peek binary changes]
    P --> D[pgoutput.py<br/>decode B/R/I/U/D/T/C]
    D --> G[group into<br/>committed transactions]
    G --> S[sink.py<br/>DuckDB transaction:<br/>mirror + changelog + checkpoint]
    S -->|after commit| A[advance slot]
    S --> R[report.py / reconcile.py]
```

| Piece | What it does | Why |
|---|---|---|
| `pgoutput` plugin | Built-in decoding plugin used by native logical replication | Works on every PostgreSQL ≥ 10 incl. RDS / Cloud SQL — no `wal2json` extension needed |
| `pgoutput.py` | Decodes the binary protocol (Begin, Relation, Insert, Update, Delete, Truncate, Commit) | Text values + type OIDs from Relation messages; handles NULLs and *unchanged TOAST* markers |
| `source.py` | `pg_logical_slot_peek_binary_changes` then `pg_replication_slot_advance` | **Peek** doesn't consume, so the slot only moves after the sink committed → at-least-once |
| `sink.py` | Applies a batch in **one DuckDB transaction** together with the checkpoint LSN | Transactions with `end_lsn <= checkpoint` are skipped → at-least-once becomes effectively-once |
| `mirror.<table>` | Current state (delete + insert by replica-identity key) | What dashboards query |
| `cdc.changelog` | Append-only history of every change as JSON | Point-in-time questions, status lead times, audit of hard deletes |
| Schema drift | A new column in a Relation message → `ALTER TABLE ADD COLUMN` in the sink | Online `ALTER TABLE` on the source doesn't break the pipeline |
| `reconcile.py` | Row-by-row comparison of source vs. mirror by primary key | Proves correctness instead of assuming it |

Recovery has two layers: on startup, if the sink's checkpoint is ahead of the slot (crash after sink commit,
before acknowledging), the slot is fast-forwarded; if a batch is re-delivered anyway, the checkpoint check
skips it.

## Results

Produced by `make run` (`python -m cdc demo`: 2,000 source transactions, seed 42, batch size 1,000) on
PostgreSQL 16 + DuckDB 2.0. **All data is synthetic** (a simulated Rhein-Main web shop); the business numbers
below only show what the pipeline makes queryable, they are not real-world findings.

**Pipeline correctness**

| Metric | Value |
|---|---|
| Source workload | 2,000 txns → 1,241 inserts, 1,094 updates, 74 hard deletes, 1 online `ALTER TABLE ADD COLUMN` |
| WAL waiting in the slot before sync | 868,832 bytes |
| Simulated crash | 309 txns (381 changes) written to DuckDB, slot **not** advanced |
| Resume | slot fast-forwarded to sink checkpoint, then 1,691 txns / 2,028 changes in 6 batches |
| Changes captured | 381 + 2,028 = **2,409 = 1,241 + 1,094 + 74** (every source change exactly once) |
| Duplicate changelog entries | **0** |
| Reconciliation `shop.customers` | 158 source rows = 158 sink rows, 0 missing / 0 extra / 0 mismatched |
| Reconciliation `shop.orders` | 1,009 source rows = 1,009 sink rows, 0 missing / 0 extra / 0 mismatched |
| Slot lag after sync | 0 bytes |
| Apply throughput | ~320 changes/s (row-by-row apply on a laptop-class sandbox; see *What I'd do next*) |

**What the changelog enables** (queries in `report.py`)

| Status first reached | Orders | Avg. hours after creation |
|---|---|---|
| cancelled | 74 | 29.6 |
| paid | 524 | 38.4 |
| shipped | 262 | 57.6 |
| delivered | 154 | 81.3 |

The 74 cancelled-then-deleted orders no longer exist in the source or the mirror, but remain in
`cdc.changelog` — a daily snapshot would never have seen them. After the online schema change,
`sales_channel` is populated for 533 of the 1,009 current orders (web 282, app 193, marketplace 58);
older rows keep `NULL`.

## How to run

```bash
make install          # pip install -r requirements-dev.txt
make run              # docker compose up postgres (wal_level=logical) + full demo
make test             # unit tests; integration tests run too when PG_DSN is set
```

Individual steps (tested on PostgreSQL 16; needs `wal_level=logical`; set `PG_DSN`):

```bash
export PYTHONPATH=src PG_DSN=postgresql://postgres:postgres@localhost:5432/postgres
python -m cdc setup                      # reset source schema, publication, slot, sink (destructive)
python -m cdc workload --transactions 2000
python -m cdc sync --simulate-crash      # or plain `sync`; re-run any time, it's incremental
python -m cdc reconcile                  # exit code 1 on any mismatch
python -m cdc report
```

Config via env vars: `PG_DSN`, `DUCKDB_PATH` (default `output/analytics.duckdb`), `CDC_SLOT`, `CDC_PUBLICATION`.

## Project structure

```
├── sql/source_schema.sql      # OLTP source tables (shop.customers, shop.orders)
├── src/cdc/
│   ├── pgoutput.py            # binary pgoutput decoder + transaction grouping
│   ├── source.py              # publication, slot, peek / advance, lag
│   ├── sink.py                # DuckDB mirror + changelog + checkpoint, schema drift, TOAST handling
│   ├── pipeline.py            # sync loop, crash recovery
│   ├── workload.py            # deterministic synthetic OLTP workload
│   ├── reconcile.py           # row-level source vs. sink comparison
│   ├── report.py              # analytics on mirror + changelog
│   ├── lsn.py                 # LSN text <-> int
│   └── __main__.py            # CLI
├── tests/                     # 39 unit tests (incl. a pgoutput encoder) + 4 PostgreSQL integration tests
├── docker-compose.yml         # PostgreSQL 16 with wal_level=logical
└── .github/workflows/ci.yml   # ruff + pytest (with Postgres) + end-to-end demo
```

## What I'd do next

- **Initial snapshot**: export a consistent snapshot when creating the slot (`EXPORT_SNAPSHOT`) to backfill
  tables that already contain data, then stream from the slot's LSN.
- **Streaming protocol** (`START_REPLICATION` with standby status updates) instead of polling the SQL
  functions, for sub-second latency; plus a heartbeat so a slot on a quiet database still advances.
- **Batched apply**: stage each batch in an Arrow table and `MERGE` it in one statement instead of row-by-row
  — the obvious lever on the ~320 changes/s.
- **Slot monitoring**: alert on `pg_wal_lsn_diff` growth — an abandoned slot retains WAL until the disk fills.
- Handle column type changes and drops explicitly (today: new columns are added, dropped ones go `NULL`).

## Interview notes

- **Why peek + advance instead of get_changes?** `get_changes` consumes immediately — a crash between reading
  and writing loses data. Peeking and acknowledging only after the sink's commit gives at-least-once; storing
  the LSN checkpoint *in the same DuckDB transaction* as the data makes replays detectable → effectively-once.
- **Why `pgoutput` and not `wal2json`/`test_decoding`?** It's built in and supported on managed Postgres, it
  respects publications (server-side table filtering), and it's one of the plugins Debezium supports, so the concepts transfer. Writing the
  decoder myself meant understanding Relation messages, replica identity and TOAST.
- **Unchanged TOAST**: for an update that doesn't touch a large out-of-line column, Postgres doesn't send that
  value. A naive sink writes `NULL` and silently corrupts data; mine keeps the existing value — there's a
  test with `STORAGE EXTERNAL` against real Postgres for exactly that.
- **Mirror + changelog**: the mirror answers "what is true now", the changelog answers "what happened" —
  lead times between statuses and hard deletes are only visible there.
- **Trust but verify**: the demo kills the pipeline mid-run on purpose and then proves with a row-level
  reconciliation and a duplicate check that the result is exact, which is how I'd want to run CDC in production.
