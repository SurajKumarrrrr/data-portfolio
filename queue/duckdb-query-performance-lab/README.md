# duckdb-query-performance-lab

A reproducible SQL performance lab on DuckDB + Parquet: it writes the same 2M-row fact table in different physical layouts, runs identical queries against each, and reads `EXPLAIN ANALYZE` output to explain *why* one layout or plan is faster.

[![CI](https://github.com/SurajKumarrrrr/duckdb-query-performance-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/duckdb-query-performance-lab/actions/workflows/ci.yml)

## Problem

"The dashboard query is slow" is one of the most common tickets a data engineer gets. The usual fixes (sort the data, partition it, change the row group size, rewrite the join) are often applied by gut feeling, and nobody checks whether they helped or why.

This project treats performance tuning as an experiment:

- same data, same logical query, only one physical choice changes at a time
- every answer is checked to be **identical** across layouts and optimizer settings, so a speed-up never hides a wrong result
- every timing comes with evidence from the query profile: row groups read, files opened, bytes read, rows flowing through each join

## Approach

```mermaid
flowchart LR
    G[datagen.py<br/>seeded NumPy<br/>orders / customers / products] --> A[(Arrow tables)]
    A -->|COPY ... ORDER BY / PARTITION_BY| L[layouts.py<br/>Parquet layouts]
    L --> E[experiments.py]
    Q[queries.py<br/>SQL templates] --> E
    E -->|timed runs| B[bench.py<br/>warm-up + median]
    E -->|EXPLAIN ANALYZE JSON| P[profiling.py<br/>row groups, files,<br/>bytes, join rows]
    B --> R[report.py<br/>results.md + results.json]
    P --> R
```

**Data.** A synthetic e-commerce star schema (orders fact, customers and products dimensions) generated from one seeded NumPy generator: 2 years of orders with growth, weekend and December seasonality, and power-law customers and products. The orders are written in random date order on purpose, which is what a fact table built from merged extracts and backfills looks like. **All data is synthetic; the numbers below describe this lab's data and machine, not any real shop.**

**Four experiments:**

1. **Layout and pruning.** Four layouts of the same rows: unsorted, sorted by date, hive-partitioned by `year/month`, sorted by customer. Five queries: a month by date range, the same month by partition columns, one week, one customer, and a full-scan aggregate.
2. **Row group size.** Date-sorted file with 10k / 51k / 123k / 492k rows per row group.
3. **Compression codec.** uncompressed vs snappy vs zstd.
4. **Optimizer ablation.** A 3-table star join written in a deliberately bad order, run with individual DuckDB optimizer rules switched off (`SET disabled_optimizers`). The one combination that would turn into a cross product is only `EXPLAIN`ed, never executed.

`profiling.py` parses `EXPLAIN (ANALYZE, FORMAT JSON)` into a `QueryProfile` (row groups scanned/total, files scanned/total, bytes read, rows out of each join). It also reads the older DuckDB key names (`operator_cardinality`, `operator_type`), which the tests cover with a fixture.

## Results

Output of `make run` (2,000,000 orders, 100,000 customers, 5,000 products, seed 42; DuckDB 2.0.1, 2 threads on a 2-vCPU Linux container; warm-cache medians of 5 runs). Full tables are written to `reports/results.md`.

**1. Layout and pruning** (default row group size of 122,880 rows; all 5 queries returned identical results on all 4 layouts)

| query | layout | median ms | row groups read | files read | bytes read |
|---|---|---|---|---|---|
| one_week | flat_unsorted | 14.28 | 17 / 17 | 1 / 1 | 7.33 MB |
| one_week | flat_sorted_date | **3.89** | 2 / 17 | 1 / 1 | 0.61 MB |
| one_week | hive_year_month | 8.74 | 1 / 26 | 24 / 24 | 0.60 MB |
| month_by_date | hive_year_month | 9.15 | 1 / 26 | 24 / 24 | 0.60 MB |
| month_by_partition | hive_year_month | **4.68** | 1 / 1 | 1 / 24 | 0.23 MB |
| month_by_partition | flat_unsorted | 18.30 | 17 / 17 | 1 / 1 | 5.80 MB |
| one_customer | flat_sorted_date | 28.00 | 17 / 17 | 1 / 1 | 10.10 MB |
| one_customer | flat_sorted_customer | **3.24** | 1 / 17 | 1 / 1 | 0.35 MB |
| full_scan_agg | flat_sorted_date | 23.83 | 17 / 17 | 1 / 1 | 4.74 MB |
| full_scan_agg | hive_year_month | 31.19 | 26 / 26 | 24 / 24 | 5.42 MB |

- Sorting by date cut the row groups read for a one-week query from 17 to 2 (8.5x) and the latency 3.7x. Sorting also shrank the file from 34.3 MB to 29.5 MB, because sorted columns compress better.
- On the hive layout, filtering on `order_date` still opened all 24 files (statistics pruning only). Filtering on the partition columns `year`/`month` opened 1 file and was 2x faster than the same month by date (4.68 vs 9.15 ms).
- No layout wins everything. The date-sorted file is 8.6x slower than the customer-sorted file for a single-customer lookup, and the 24-file hive layout is the slowest for full scans (31.2 vs 23.8 ms) because of per-file overhead.

**2. Row group size** (date-sorted file)

| rows per group | row groups | size MB | one-week ms | full-scan ms |
|---|---|---|---|---|
| 10,240 | 196 | 32.10 | 8.57 | 55.31 |
| 51,200 | 40 | 30.74 | 4.52 | 30.60 |
| 122,880 | 17 | 29.47 | 4.57 | 21.66 |
| 491,520 | 5 | 28.75 | 4.57 | 18.86 |

Tiny row groups did not make the selective query faster here. They made the full scan 2.9x slower than the largest groups and the file 12% bigger. At this data size, the default 122,880 is a good middle ground.

**3. Compression codec** (date-sorted file, full-scan aggregate)

| codec | size MB | full-scan ms |
|---|---|---|
| uncompressed | 60.87 | 24.36 |
| snappy | 42.97 | 26.67 |
| zstd | 29.47 | 19.42 |

zstd was both the smallest (2.1x smaller than uncompressed) and the fastest on this machine. On a local SSD with a warm page cache, fewer bytes to decode beat the cheaper codec.

**4. Optimizer ablation** (star join; identical results in all executed configs)

| disabled optimizers | median ms | rows out of scans | rows out of joins |
|---|---|---|---|
| none (default) | 38.27 | 111,207 | 121,010 |
| join_filter_pushdown | 42.61 | 2,100,008 | 121,592 |
| join_filter_pushdown, join_order | 49.16 | 2,100,008 | 1,772,923 |
| filter_pushdown | 76.03 | 2,105,000 | 6,000,000 |
| filter_pushdown, join_order | *EXPLAIN only*: the plan contains a `CROSS_PRODUCT` | | |

- By default, DuckDB's dynamic join filter pushes the 8 matching product IDs into the fact scan, so only 111k of 2.1M rows ever leave the scans.
- Without join reordering, the plan joins the unselective customer dimension first. Its first join produces 1.66M intermediate rows instead of 11.8k, and the total join output grows 14.6x.
- Without filter pushdown, all filters run after the joins: 6M join rows and 2x the latency of the default plan.
- At 2M rows the hash joins are cheap enough that the wall-clock gap (38 → 49 ms) is much smaller than the gap in rows processed. The row counts are the signal that grows with the data.

## How to run

```bash
make install     # pip install -r requirements.txt
make test        # 32 pytest tests, ~5 s
make run         # full lab on 2M rows (~20 s), writes reports/results.{md,json}

# smaller / different runs
PYTHONPATH=src python -m perflab.cli --rows 500000 --repeats 3 --threads 4
```

Absolute timings depend on the machine. The ratios and the profile counters (row groups, files, join rows) are the reproducible part.

## Project structure

```
src/perflab/
  datagen.py      seeded synthetic star schema (Arrow tables)
  layouts.py      Parquet layout specs, COPY writer, parquet_metadata stats
  queries.py      SQL templates shared by every layout
  profiling.py    EXPLAIN (ANALYZE, FORMAT JSON) parser -> QueryProfile
  bench.py        warm-up + repeated timing, result fingerprints
  experiments.py  the four experiments + run_all
  report.py       Markdown/JSON report
  cli.py          command line entry point
tests/            32 tests incl. profile fixtures for DuckDB 2.x and legacy formats
```

## What I'd do next

- Add cold-cache runs (drop the OS page cache between runs) and an object-store variant (MinIO/S3) where file count and bytes read cost much more.
- Compare against the same queries on a native DuckDB table and on Polars, and test Z-ordering/Hilbert sorting for multi-column filters.
- Track results across commits in CI and fail a build when a query regresses by more than X%.
- Scale to 50M+ rows to show where join order starts to dominate wall-clock time (spilling to disk).

## Interview notes

- **Measure the mechanism, not just the stopwatch.** Timings are noisy; row groups read, files opened and join output rows are deterministic. I assert on those in the tests, so the pruning behaviour is checked on every CI run.
- **Correctness first.** Every layout and optimizer setting must return the same result (order-insensitive fingerprint with float rounding) before its timing counts.
- **Partitioning only helps if queries filter on the partition column.** The hive layout opened all 24 files when filtered by `order_date` and 1 file when filtered by `year`/`month`. In a real pipeline I'd expose the partition columns in the semantic layer or derive them in the query.
- **Physical layout is a trade-off for a workload.** Sort by the most common filter (date for time-series dashboards, customer for account lookups), and keep row groups large enough that full scans don't pay per-group overhead.
- **Optimizer ablation shows what the engine already does for you:** filter pushdown, dynamic join filters and cost-based join order. Turning them off one at a time shows how much each rule is worth. It is also why a "smart" manual rewrite often changes nothing in a modern engine.
