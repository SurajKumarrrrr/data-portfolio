# dataprof — data profiling CLI for CSV & Parquet

[![CI](https://github.com/SurajKumarrrrr/cli-data-profiler/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/cli-data-profiler/actions/workflows/ci.yml)

One command turns a CSV or Parquet file into a self-contained HTML report (no JavaScript, no
external assets) plus a JSON profile, flags data-quality problems, and can fail a CI job
when it finds them.

```bash
dataprof data/orders.csv --json profile.json --fail-on warning
```

## Problem

The first hour with a new data extract is usually the same: open it in a notebook, run
`df.info()` and `df.describe()`, then slowly discover that dates are strings, a "numeric"
column has `n/a` in it, `Germany` and `germany ` are different countries, and a batch was
loaded twice. Heavy profiling tools exist, but they are big dependencies and awkward to drop
into a pipeline. I wanted a small, installable tool that:

- understands what a column **means** (date, boolean, identifier, category), not just its dtype,
- turns findings into **actionable alerts** with severities,
- produces an artefact a colleague can open without Python (a static HTML file),
- and works as a **quality gate** in CI via exit codes.

## Approach

```mermaid
flowchart LR
    A[CSV / TSV / Parquet] -->|io.load_table<br/>read as raw strings,<br/>optional seeded sample| B[DataFrame]
    B -->|inference.infer_type| C[Semantic types]
    C -->|profile.profile_column| D[TableProfile<br/>stats + histograms]
    D -->|alerts.evaluate<br/>rule functions + thresholds| E[Alerts]
    E -->|--ignore RULE:COLUMN| F[Accepted alerts removed]
    D --> G[report.html<br/>Jinja2 + inline SVG]
    D --> H[profile.json]
    F --> I{--fail-on?}
    I -->|exit 0 / 1| J[CI gate]
```

- **Read raw, infer once.** CSVs are loaded with `dtype=str`, so type inference happens in one
  place instead of being split between pandas' parser and my code. Parquet columns keep their
  native types; a test checks that CSV and Parquet versions of the same data get the same
  semantic types.
- **Semantic types:** `numeric`, `categorical`, `boolean` (incl. `ja/nein`, `0/1`), `datetime`,
  `identifier`, `text`, `empty`. The order of the checks matters: booleans before numbers (so
  0/1 flags aren't averaged), numbers before dates (so integers aren't read as timestamps). A
  column counts as numeric if ≥95% of values parse, which lets the profiler *report* the
  bad 5% instead of giving up. A decimal comma (`3,5`) is accepted as a fallback.
- **Per-type statistics:** quantiles, skew, zeros, IQR outliers and histograms for numbers;
  range, gaps (empty days/months) and weekend share for dates; length, whitespace and
  case-variant counts for strings; top values for categories.
- **Alerts** are small rule functions (`missing`, `empty_column`, `constant`, `unparseable`,
  `duplicate_rows`, `whitespace`, `inconsistent_categories`, `datetime_gaps`, plus info-level
  `skewed`, `outliers`, `zeros`, `identifier`, `high_cardinality`), with thresholds in one
  frozen dataclass.
- **CI gate:** `--fail-on {info,warning,error}` sets exit code 1; `--ignore missing:review_text`
  records an accepted, known issue instead of loosening thresholds for everything.
- **Large files:** `--sample N` profiles a reproducible random sample (seeded).

## Results

> **The data is synthetic.** `dataprof.synthetic` generates a fake e-commerce orders table
> (fixed seed) and deliberately plants 9 known quality issues, so I can measure whether
> the alerts find them. None of the numbers below describe a real shop.

Planted issues: an empty legacy column, ~1% duplicate rows (double-loaded batch), ~8%
missing e-mails, messy country labels (`germany`, `Germany `, `GERMANY`), a constant
`currency` column, non-numeric junk in `quantity`, a missing month of orders (outage), and
~6% missing `delivery_days`.

Output of `make run` / `make evaluate` (50,000 generated rows → 45,844 after removing the
"outage" month, 15 columns, 5.0 MB CSV; timings on the build sandbox):

| Check | Result |
|---|---|
| Planted issues detected (warning/error) | **9 / 9** (recall 1.00) |
| Precision of warning/error alerts | 0.90 (9 of 10) |
| … after `--ignore missing:review_text` | **1.00** |
| Warning/error alerts on the clean variant (same ignore) | **0** |
| Profiling time, 45,844-row CSV, end to end | 1.8 s |
| Same data as Parquet | 1.5 s |
| `--sample 10000` | 0.6 s, recall 0.89 (misses duplicate rows) |
| Tests | 41 passed, 96% line coverage |

What the profiler reported on the messy file:

```
orders.csv: 45,844 rows × 15 columns (1.81s)
  missing cells 8.54% · duplicate rows 500 · types boolean=1, categorical=5, datetime=1, empty=1, numeric=6, text=1
  alerts: 1 error, 9 warning, 4 info
    ERROR   [legacy_coupon] Column has no non-null values
    WARNING 500 duplicate rows (1.09%)
    WARNING [customer_email] 7.78% missing values
    WARNING [order_date] 1 empty month(s) between min and max date
    WARNING [country] 424 value(s) with leading/trailing whitespace
    WARNING [country] 18 category label(s) differ only by case/whitespace
    WARNING [quantity] 173 value(s) could not be parsed as numeric
    WARNING [delivery_days] 6.06% missing values
    WARNING [currency] Column has a single distinct value
    WARNING [review_text] 14.31% missing values
```

Two honest observations:

- The one "false positive" is `review_text` being 14% empty. That is a **correct** finding;
  it just isn't one of the planted bugs, because reviews are optional by design. This is
  exactly why `--ignore RULE:COLUMN` exists: accept known issues explicitly in the pipeline
  config instead of raising the global missing-value threshold.
- **Sampling hides duplicates.** With a 10,000-row sample (~22%), both copies of a
  duplicated row survive only ~5% of the time, so the duplicate rate drops far below the
  0.5% threshold. Row-level checks such as duplicates should run on the full table (or on a
  hash of every row) even when column statistics are sampled.

The 4 info alerts (`customer_email` high cardinality, `unit_price_eur` skew 4.16 and 7.1%
IQR outliers, `discount_pct` 59.9% zeros) are expected properties of the generator's
log-normal prices and mostly-undiscounted orders, which is why they are info, not warning.

## How to run

```bash
make install        # pip install -e ".[dev]"  (Python 3.11+)
make test           # pytest
make run            # generate sample data, write reports/orders_profile.html + .json
make evaluate       # precision/recall of alerts against the planted issues

# on your own files
dataprof sales.parquet -o sales_report.html
dataprof export.tsv --sample 100000 --json export.json
dataprof daily_load.csv --no-html --fail-on warning --ignore missing:comment   # CI gate
python -m dataprof --help
```

Exit codes: `0` ok, `1` alerts at or above `--fail-on`, `2` usage error (missing file,
unsupported format, bad `--ignore` spec).

## Project structure

```
src/dataprof/
  cli.py          argparse entry point, terminal summary, exit codes
  io.py           CSV/TSV/Parquet loading, seeded sampling
  inference.py    semantic type inference (+ decimal-comma and boolean parsing)
  profile.py      ColumnProfile / TableProfile, per-type statistics and histograms
  alerts.py       rule functions, thresholds, ignore specs, severity handling
  report.py       Jinja2 HTML rendering with inline SVG bars, JSON export
  synthetic.py    deterministic orders generator with planted issues
  templates/report.html.j2
scripts/
  make_sample_data.py   write data/orders.csv, .parquet and a clean variant
  evaluate_alerts.py    recall/precision of alerts vs. planted issues, timings
tests/                  41 tests: inference, statistics, alerts, CLI, report
```

## What I'd do next

- Compute row-level checks (duplicates, row hashes) on the full file even when sampling,
  and read large files in chunks with DuckDB or Polars instead of loading everything into pandas.
- `dataprof diff old.json new.json` to detect schema and distribution drift between two
  loads (PSI for numeric columns, new/vanished categories).
- Load thresholds and ignores from a `dataprof.toml` so each dataset can keep its own
  config in version control.
- Correlations / association matrix and a "near-unique" alert (e.g. `order_id` is 98.9%
  unique here *because* of the duplicates, so it is no longer recognised as an identifier).

## Interview notes

- **Why read CSVs as strings?** pandas' type guessing silently turns a column with one `n/a`
  into `object` and a column of zip codes into integers. Reading raw values and inferring
  types in one module makes the behaviour explicit and testable, and lets me *count* the
  values that don't parse instead of hiding them.
- **Measuring a data-quality tool:** I planted known issues in synthetic data and treated
  detection as a classification problem (recall 9/9, precision 0.90 → 1.00 with one explicit
  ignore, zero warnings on clean data). Those checks are pytest tests, so a rule change that
  causes misses or noise fails CI.
- **Exit codes make it a pipeline component:** `--fail-on warning` lets the same tool run in
  GitHub Actions or as an Airflow task that stops a bad load before it reaches the warehouse;
  `--ignore` documents accepted exceptions instead of loosening global thresholds.
- **Sampling trade-off:** column statistics stay stable on a 10k sample (3× faster), but
  duplicate detection breaks, because pairs rarely survive sampling. Knowing which checks are
  sample-safe matters more than the speed-up.
- **Static HTML on purpose:** inline SVG and no JavaScript means the report can be emailed,
  attached to a ticket or uploaded as a CI artefact and opened anywhere, which matters when
  the reader is a business stakeholder rather than a developer.
