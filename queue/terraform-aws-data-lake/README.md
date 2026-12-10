# terraform-aws-data-lake

**An S3 + Glue + Athena data lake in Terraform, with a Glue ETL job and SQL you can test on a laptop, plus security checks that run in CI on every push.**

[![ci](https://github.com/SurajKumarrrrr/terraform-aws-data-lake/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/terraform-aws-data-lake/actions/workflows/ci.yml)

> **Plan-only project.** The infrastructure is written to be deployable, but it was not
> applied to a real AWS account. CI checks it with `terraform fmt`, `validate`, `tflint`,
> `checkov` and custom policy tests, none of which need AWS credentials. The ETL job and the
> Athena queries run for real, locally, on **synthetic** bike-sharing data. The numbers below
> describe that generated data, not real-world Frankfurt traffic.

## Problem

A (fictional) Frankfurt bike-sharing operator drops a CSV export of yesterday's trips into
S3 every night. Analysts want to query it with SQL, but they don't want to manage servers,
and the security team has rules: everything encrypted with a customer-managed key, no public
buckets, TLS only, least-privilege IAM, and a cap on how much each query can scan.

The usual failure modes are infrastructure clicked together in the console that nobody can
reproduce, an ETL script that only works once it's deployed, and security reviews done by eye.

## Approach

```mermaid
flowchart LR
    V[Vendor CSV export] -->|daily drop| RAW[(S3 raw<br/>trips/dt=D/*.csv)]
    T[Glue trigger<br/>cron 03:15 UTC] --> J[Glue Python shell job<br/>glue_jobs/clean_trips.py]
    RAW --> J
    J -->|valid rows| CUR[(S3 curated<br/>Parquet, dt partitions)]
    J -->|rejected rows + reason| Q[(S3 curated<br/>quarantine/)]
    CUR --> GC[Glue Data Catalog<br/>partition projection]
    GC --> A[Athena workgroup<br/>SSE-KMS results, 1 GB scan cap]
    A --> R[(S3 athena-results)]
    KMS{{KMS key, rotation on}} -.encrypts.-> RAW & CUR & R & GC
    RAW & CUR & R -.access logs.-> LOG[(S3 logs)]
```

**Terraform** (`terraform/`, three local modules):

| Module | What it creates | Notable decisions |
|---|---|---|
| root | KMS key + alias, module wiring | One customer-managed key with yearly rotation; key policy lets CloudWatch Logs encrypt Glue logs |
| `storage` | 4 buckets (raw, curated, athena-results, logs) via one `for_each` map | Public access fully blocked, versioning, SSE-KMS (logs bucket uses SSE-S3 because S3 access logging can't write to KMS targets), TLS-only bucket policy, lifecycle rules (raw expires after 90 days, Athena results after 30), access logging |
| `catalog` | Glue database, `raw_trips` (CSV) and `trips` (Parquet) tables, Glue job + daily trigger, IAM role, Glue security configuration, catalog encryption | **Partition projection** instead of a crawler, so there's no crawler cost and no `MSCK REPAIR`. Column definitions are read from `schemas/curated_trips.json`, the same file the ETL is tested against |
| `query` | Athena workgroup + one named query per `sql/*.sql` file | `enforce_workgroup_configuration` stops users overriding encryption or the output location; `bytes_scanned_cutoff_per_query` caps cost |

**ETL** (`glue_jobs/clean_trips.py`): a Glue Python shell job (Python 3.9, pandas + pyarrow).
All I/O goes through `pyarrow.fs`, so the same code reads `s3://` in Glue and local folders in tests.

- 8 ordered validation rules. Each rejected row is written to quarantine with the first rule
  it broke, so nothing is dropped without a trace.
- Exact re-sends are dropped. When two rows share a `trip_id` but differ, the first one wins
  and the other is quarantined as `duplicate_trip_id`.
- Prices are parsed from the German decimal comma (`"2,50"`), and timestamps are written as
  millisecond Parquet timestamps so Athena/Hive can read them.
- **Idempotent by design.** Delivery D writes only files named `part-D.parquet`, into
  partitions D-1 and D (trips are capped at 24h). Re-running D first deletes its own old
  files there, so a re-run or corrected re-delivery never duplicates rows or overwrites
  other days.

**Testing without AWS:**
- `tests/test_terraform_policies.py` parses the HCL with `python-hcl2` and checks the team
  rules: every bucket has all its hardening companions, KMS everywhere except the log bucket,
  TLS deny statement, key rotation, Athena enforcement, Glue security config, no wildcard
  IAM actions or resources, every variable typed and documented, and pinned provider versions.
- `tests/test_sql.py` runs every Athena `.sql` file on DuckDB over the job's real Parquet
  output, with a `trips` view that keeps `dt` as a string just like the Glue partition key.
  It also checks that the different aggregations add up to the same trip count.
- `checkov` and `tflint` (all rules of the bundled Terraform ruleset) run in CI.

## Results

From `make run` (14 synthetic daily deliveries, 2026-11-16 to 2026-11-29, seed 42), `make test` and `make scan`:

| Metric | Value |
|---|---|
| Raw rows read | 26,167 |
| Curated rows written | 25,127 (96.0%) |
| Rows quarantined | 1,040 (4.0%, matching the generator's injected error rate) |
| Quarantine reasons | missing_required_field 185 · unparseable_timestamp 178 · end_not_after_start 176 · invalid_price 169 · duplicate_trip_id 167 · unknown_bike_type 165 |
| Partitions / Parquet files | 15 partitions (14 days + overnight trips starting 2026-11-15), 28 files |
| Re-run of day 1 | still 28 files, same row count → idempotent |
| Storage | 2.5 MB raw CSV → 0.86 MB Parquet (Snappy) |
| pytest | 50 tests passed |
| checkov | 110 passed, 0 failed, 3 skipped inline (KMS key policy `*` resource) + 5 checks skipped in config with reasons (see `.checkov.yaml`) |

Athena queries, run locally on DuckDB (synthetic data):

- `daily_kpis`: about **1,932 trips per weekday vs 1,449 per weekend day**; 25,122 trips and
  €23,678 revenue in the window; e-bike share 33.5–36.8% per day.
- `hourly_demand`: peaks at **17:00 (2,360 trips)** and **08:00 (2,082)**, the commuter pattern
  the generator was built with.
- `rider_segments`: casual e-bike rides average **€3.08**, member classic rides **€0.12**
  (members get 30 free minutes and most rides last about 16 minutes).
- `top_start_stations`: the busiest station (FFM-001) has 3,423 starts, and 87% of them end
  at a different station. That's the rebalancing signal.

Not verified here: `terraform validate`, `fmt` and `tflint` need the Terraform binary, so they
run only in GitHub Actions (see the CI badge). Nothing was applied to AWS, so there are no cost
or latency numbers from a real deployment.

## How to run

```bash
make install     # Python deps (pandas, pyarrow, duckdb, python-hcl2, checkov, ...)
make test        # ETL unit tests, SQL-on-DuckDB tests, Terraform policy tests
make run         # generate synthetic data -> run Glue job per day -> run Athena SQL locally
make scan        # checkov security scan of the Terraform code
make tf-check    # terraform fmt/init -backend=false/validate (needs Terraform >= 1.6)
```

To deploy for real (this costs money; Glue Python shell at 0.0625 DPU is billed per second):

```bash
cp terraform/backend.hcl.example terraform/backend.hcl         # your state bucket + lock table
cp terraform/terraform.tfvars.example terraform/terraform.tfvars
make plan                                                       # review, then terraform apply tfplan
```

Note: `aws_glue_data_catalog_encryption_settings` is a per-account, per-region setting.
In a shared account, coordinate before applying.

## Project structure

```
terraform/
  versions.tf providers.tf variables.tf main.tf outputs.tf   root module (KMS + wiring)
  modules/storage/   S3 buckets and their hardening
  modules/catalog/   Glue catalog, tables, ETL job, trigger, IAM
  modules/query/     Athena workgroup + named queries from sql/
  .tflint.hcl
glue_jobs/clean_trips.py   Glue job (also runs locally)
schemas/curated_trips.json schema shared by Terraform and the ETL tests
sql/*.sql                  Athena queries (deployed as named queries, tested on DuckDB)
datagen/generate.py        deterministic synthetic raw deliveries
scripts/                   local end-to-end runner and DuckDB query runner
tests/                     pytest suite
.checkov.yaml              scan config with justified skips
```

## What I'd do next

- Run `terraform plan` in CI through GitHub OIDC with a read-only AWS role, and post the
  plan as a PR comment (Atlantis or a plain workflow).
- Add the `tflint-ruleset-aws` plugin for provider-specific checks (invalid types, deprecated arguments).
- Lake Formation for column-level permissions (for example hiding prices from some analysts).
- Switch the job to Glue Spark or an Iceberg table once daily volume outgrows a single Python shell worker.
- Use S3 event notifications to trigger the job when a file lands, instead of on a fixed schedule.
  Add cross-region replication for the curated bucket in prod.
- Add a CloudWatch alarm on the quarantine rate, read from the job's JSON metrics log line.

## Interview notes

- **Why partition projection instead of a Glue crawler?** The layout is known up front
  (`dt=YYYY-MM-DD`), so Athena can compute the partitions itself. No crawler runs, no schema
  drift from guessing, and new days can be queried right away.
- **How is the ETL idempotent?** Output files are named after the delivery date, not the
  partition. A re-run replaces exactly its own files in the only two partitions it can touch,
  so late deliveries and re-runs are safe without a table format like Iceberg.
- **Why policy tests in pytest when checkov exists?** checkov covers generic best practice,
  but it gave false positives on `for_each` companion resources. The pytest tests encode
  *our* rules precisely (for example "only the log bucket may skip KMS"), run in
  milliseconds, and are why those checkov skips are safe. Each skip has a written reason.
- **One schema, two consumers.** The Glue table columns come from `schemas/curated_trips.json`
  via `jsondecode(file())`, and a test checks that the ETL's Arrow schema matches it, so the
  catalog and the data can't drift apart unnoticed.
- **Cost guardrails are infrastructure too.** Lifecycle expiry, a 0.0625 DPU Python shell job
  instead of Spark for MB-scale data, Parquet + Snappy (2.5 MB → 0.86 MB) and a per-query
  scan cap in the Athena workgroup.
