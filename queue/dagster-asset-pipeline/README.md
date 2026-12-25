# dagster-asset-pipeline

A Dagster pipeline built from software-defined assets. It ingests daily bike-sharing trips into DuckDB with partitioned, idempotent loads, quarantines bad rows, runs asset checks on every partition and produces a rebalancing report for operations.

![CI](https://github.com/SurajKumarrrrr/dagster-asset-pipeline/actions/workflows/ci.yml/badge.svg)

> **Data note:** the 36 station names and coordinates are modelled on real Frankfurt am Main locations, but **every trip is synthetic**. A seeded generator in `src/bikeflow/generate.py` creates them, with a commute pattern and deliberate data errors built in. The numbers below show that the pipeline works. They are not facts about any real bike-sharing system.

## Problem

A bike-sharing operator receives one trip log per day. The log arrives late and with defects:
- the same rows are delivered twice (at-least-once delivery)
- some trips have no end station
- some trips have a clock skew where the bike "returns before it left"

Three teams need this data:
- **Analysts** want clean trips and per-station metrics.
- **Operations** wants to know which stations keep running empty or overflowing, so vans can move bikes before the morning peak.
- **Data engineering** needs to backfill or re-run any single day safely, and to be alerted when a delivery is worse than usual.

A cron job running a script cannot answer "which day is broken, and what depends on it?". An asset-based orchestrator can, because it models the tables themselves, their partitions and their quality checks.

## Approach

```mermaid
flowchart LR
    G[Source system<br/>daily trip log] --> R[raw_trips<br/>daily partition]
    S[stations<br/>dimension] --> R
    R --> C[clean_trips<br/>daily partition]
    R -. rejected rows .-> Q[(quarantine_trips<br/>with reason)]
    C --> M[daily_station_metrics<br/>daily partition]
    M --> RB[rebalancing_report<br/>all days]
    C -.- K1{{check: quarantine rate &lt; 5%<br/>severity ERROR}}
    C -.- K2{{check: unique ids,<br/>duration bounds}}
    M -.- K3{{check: net flow<br/>sums to zero}}
```

- **Software-defined assets** (`assets.py`): each table is an asset with lineage (`deps`), a group (ingest / transform / marts) and run metadata (row counts, quarantine rate, top stations) shown in the Dagster UI.
- **Daily partitions** (`DailyPartitionsDefinition`, Europe/Berlin): every partitioned asset writes only its own day. Each write is a `DELETE … WHERE date = ?` plus an `INSERT` inside one DuckDB transaction, so a retry or backfill never creates duplicates.
- **Logic kept apart from orchestration** (`warehouse.py`): all SQL lives in plain functions that take a DuckDB connection. The assets are thin wrappers around them, so the business rules can be unit-tested without Dagster.
- **Quarantine instead of drop**: rejected rows go to `quarantine_trips` with the first rule they failed (`unknown_station`, `bad_duration`, `duplicate`), so they can be inspected and replayed.
- **Asset checks**: these run after each partition. The quarantine-rate check has `ERROR` severity, so a bad delivery turns the run red. The flow-conservation check (Σ net flow = 0 across all stations) is a cheap invariant that catches join or filter bugs in the mart.
- **Resources**: `DuckDBWarehouse` is a `ConfigurableResource`. Tests point it at a temp file, and production could swap it for MotherDuck or Postgres without touching any asset code.
- **Schedules**: `daily_trips_job` runs at 02:15 Berlin time for the previous complete day (built with `build_schedule_from_partitioned_job`). A weekly job refreshes the dimension and the cross-day report.
- **CLI backfill** (`pipeline.py`): materialises a date range with Dagster's in-process executor, using the same assets and checks as the schedule. It then re-runs day 1 to prove idempotency and writes `reports/summary.md` and `reports/summary.json`.

## Results

Output of `make run`: a 28-day backfill from 2026-06-01 with seed 42 on a fresh DuckDB file (synthetic data, single laptop-class CPU).

| Metric | Value |
|---|---|
| Partitions succeeded | 28 / 28 |
| Asset checks passed | 84 / 84 (3 per partition) |
| Backfill wall time (stations + 28 partitions × 3 assets + checks) | 11.5 s |
| Raw rows delivered | 48,147 |
| Clean trips | 47,441 |
| Quarantined | 706 (1.47%): 242 unknown station, 236 bad duration, 228 duplicates |
| Re-run of 2026-06-01 | succeeded, all table row counts unchanged (idempotent) |

The mart recovers the commute pattern built into the generator. Net flow is arrivals minus departures per station and day, with the morning window being trips that start between 06:00 and 10:59:

| Station kind | Avg morning net flow | Avg daily net flow |
|---|---:|---:|
| residential | −14.5 | +1.0 |
| hub | −0.7 | +4.6 |
| leisure | +0.4 | +1.7 |
| business | +25.9 | −3.8 |

These are the top 5 stations in the rebalancing report (`artifacts/rebalancing_report.csv`):

| Station | Kind | Avg departures/day | Avg net flow/day | Imbalance ÷ capacity | Action |
|---|---|---:|---:|---:|---|
| Konstablerwache | hub | 91.5 | +6.1 | 0.15 | collect bikes |
| Niederrad Bürostadt | business | 63.6 | −5.5 | 0.23 | deliver bikes |
| Riedberg Campus | business | 65.2 | −5.5 | 0.23 | deliver bikes |
| Bankenviertel Taunusanlage | business | 64.9 | −5.1 | 0.21 | deliver bikes |
| Bockenheimer Warte | business | 64.1 | −5.0 | 0.21 | deliver bikes |

How to read this: business stations fill up by about 26 bikes in the morning, but over a full day they lose about 4 more bikes than they receive. The generator's evening peak is stronger than its morning peak, so a planner who only looked at the morning would send vans the wrong way. Because the data is synthetic, this is a property of the simulation, not a finding about Frankfurt.

The test suite has 18 tests. It covers cleaning rules, idempotency, partition isolation, metric zero-fill, flow conservation, Dagster definitions, a check that is forced to fail, run metadata and schedule-to-partition mapping.

## How to run

```bash
make install   # Python 3.11+
make test      # 18 pytest tests, no network needed (make lint for ruff)
make run       # 28-day backfill -> reports/summary.md, artifacts/bikeflow.duckdb
make ui        # Dagster UI at http://localhost:3000 (asset graph, partitions, checks)
```

You can also run a different range: `PYTHONPATH=src python -m bikeflow.pipeline --start 2026-03-01 --days 60 --seed 7`.
In the UI you can materialise single partitions, launch a backfill over a range and inspect check results per day.

## Project structure

```
src/bikeflow/
  generate.py     # deterministic synthetic stations + trips, injected defects
  warehouse.py    # DuckDB DDL and idempotent partition-scoped SQL steps
  assets.py       # Dagster assets, asset checks, DuckDB resource, partitions
  definitions.py  # Definitions: jobs, schedules, resources (dagster dev -m bikeflow.definitions)
  pipeline.py     # CLI backfill + idempotency re-run + report writer
tests/
  test_generate.py   # determinism, injected defects, helpers
  test_warehouse.py  # cleaning rules, idempotency, metrics, report
  test_dagster.py    # definitions, partition runs, failing check, metadata, schedule
```

## What I'd do next

- Replace the generator with a real open trip feed: a sensor that detects a new file, plus `DynamicPartitionsDefinition` for deliveries that come late.
- Add freshness policies and declarative automation (`AutomationCondition.eager()`) so the marts update when upstream partitions land, instead of on a fixed schedule.
- Move the SQL transforms to dbt and load them through `dagster-dbt`, so each dbt model becomes an asset with column-level lineage.
- Run on Postgres or MotherDuck with a run queue and concurrency limits, and send check failures to Slack or Teams.
- Add a short-horizon demand forecast per station, so rebalancing is planned before the imbalance happens.

## Interview notes

- **Why assets instead of tasks?** The tables are what people care about. Dagster knows `daily_station_metrics[2026-06-14]` depends on `clean_trips[2026-06-14]`, so a broken day can be re-materialised along with everything downstream of it, and nothing else.
- **Idempotency by design:** every write is delete-partition-then-insert inside one transaction. The CLI proves it by re-running a day and comparing row counts in all five tables.
- **Quarantine instead of silent drops:** bad rows keep a reason code. The `ERROR`-severity check turns a "quietly worse delivery" into a red run, and the 5% threshold sits well above the normal 1.5% defect rate.
- **Testability:** the SQL lives in plain functions with an injected connection. Unit tests run in an in-memory DuckDB, and Dagster tests use `materialize()` with an ephemeral instance. Neither needs a daemon or the network.
- **Invariant checks are cheap and powerful:** every trip leaves one station and arrives at another, so net flow must sum to zero each day. A wrong join or filter breaks that immediately.
