# aws-s3-lambda-etl-moto

Event-driven ETL on AWS: a file lands in S3, a Lambda function validates it and writes partitioned Parquet. It handles bad rows, duplicate events and corrected re-uploads, and the whole thing is tested offline with [moto](https://github.com/getmoto/moto), so no AWS account is needed.

[![CI](https://github.com/SurajKumarrrrr/aws-s3-lambda-etl-moto/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/aws-s3-lambda-etl-moto/actions/workflows/ci.yml)

## Problem

A retail chain's tills export a file of order lines per store and day. The files arrive in mixed formats (CSV, JSON lines, some gzipped) and with typical defects: blank fields, negative quantities, German decimal commas (`12,99`), unknown currencies, broken timestamps, lines exported twice, and the occasional till firmware update that renames a column. Analysts want **one clean, typed, EUR-normalised Parquet table partitioned by order date**, and they want it within seconds of the upload.

The real difficulties in serverless ETL aren't the transformations. They are:

- **At-least-once delivery.** S3 can send the same notification twice, so processing must be idempotent.
- **Corrections.** A store re-uploads a fixed file, and its old output must be *replaced*, not added to.
- **Bad data.** One bad row must not block a file, and one bad file must not block the pipeline.
- **Testability.** Cloud code that can only be tested by deploying is code nobody tests.

## Approach

```mermaid
flowchart LR
    T[Store tills] -->|PUT csv / jsonl / .gz| R[(S3 raw<br/>incoming/orders/)]
    R -- ObjectCreated event --> L[Lambda<br/>s3etl.handler]
    L --> M{manifest:<br/>same ETag seen?}
    M -- yes --> S[skip: no-op]
    M -- no --> V[parse as text<br/>validate rows]
    V -- valid --> C[(S3 curated<br/>orders/order_date=YYYY-MM-DD/*.parquet)]
    V -- invalid rows --> Q[(S3 quarantine<br/>rows/*.rejects.jsonl)]
    V -- schema error --> QF[(S3 quarantine<br/>files/* + error.json)]
    C --> MF[write manifest last<br/>= commit marker]
```

| Concern | How it's handled |
|---|---|
| Event parsing | `events.py` URL-decodes keys (S3 sends `store+ST007.csv` for `store ST007.csv`) and skips other prefixes, suffixes and non-create events instead of failing |
| Validation | `transform.py` reads every column as **text** first, then applies rules in order. Each rejected row records the *first* rule it broke |
| Duplicates in a file | judged only among otherwise-valid rows, so a broken copy can't knock out its valid twin (a unit test caught exactly this bug) |
| Partitioning | by **event date** (`ordered_at`), not upload date, so late arrivals land in the correct day |
| Idempotency | deterministic output keys (`order_date=…/<source-file>.parquet`) plus a per-source **manifest** holding the processed ETag. A replayed event is a no-op, and a crash before the manifest is written is safe to retry |
| Corrections | a new ETag for the same source key triggers reprocessing. Partitions that the old version wrote and the new one doesn't are deleted |
| Bad files | a missing required column sends the whole file to quarantine, alongside an `error.json` explaining why |
| Observability | one JSON log line per file (rows in/valid/rejected, duration), ready for CloudWatch Logs Insights |
| Infra | `infra/template.yaml` (AWS SAM): buckets, S3 trigger with a prefix filter, least-privilege policies, DLQ, and a quarantine lifecycle rule. Raw and curated are separate buckets, so the function can't trigger itself |

## Results

`make run` simulates a week of uploads against moto's in-memory S3 (seed 42). **All data is synthetic**: stores, SKUs and prices come from a seeded generator, and defects are injected at about 3% of rows. The figures below show the pipeline's behaviour. They are not business findings.

| Metric | Value |
|---|---|
| Files uploaded (6 stores × 7 days + 2 edge cases) | 44 |
| Files processed / quarantined (renamed column) | 43 / 1 |
| Rows in → valid / rejected | 4,707 → 4,564 / 143 (3.0%) |
| Rejects by reason | bad_quantity 28 · duplicate 27 · bad_timestamp 26 · unknown_currency 23 · missing_value 20 · bad_price 19 |
| Duplicate events replayed / skipped as no-op | 8 / 8 |
| Corrected re-upload (`ST001_20261201.csv`) | reprocessed, 1 stale partition deleted |
| Curated Parquet files / date partitions | 81 / 8 |
| Curated rows / duplicate order lines in curated zone | 4,559 / **0** |
| Median handler time per file (moto, in-memory S3) | ~22 ms |
| Total revenue (synthetic, EUR) | 566,425.73 |

The 8 partitions include `2026-11-30`, which holds only late-arriving orders that came in with the 1 December files (EUR 3,499.87). The 5 fewer curated rows (4,564 → 4,559) are the late rows the corrected re-upload removed, and their stale partition file was deleted with them. Timing numbers come from in-memory S3 and say nothing about real Lambda latency.

## How to run

```bash
make install   # pip install -r requirements.txt
make test      # 26 tests, all offline (moto)
make lint      # ruff
make run       # full simulation -> reports/run_summary.json
```

Python 3.11+. CI runs lint, the tests and a 3-day smoke simulation on every push.

## Project structure

```
src/s3etl/
  config.py     settings from ETL_* environment variables
  events.py     S3 event parsing (URL-decoding, filtering) + event builder for tests
  transform.py  pure pandas validation/typing/EUR conversion (no AWS)
  storage.py    S3 read (gzip), Parquet/JSONL writes, manifests, batch delete
  handler.py    lambda_handler: idempotency, partitioned writes, quarantine, stale cleanup
  generate.py   deterministic synthetic POS exports with injected defects
  simulate.py   end-to-end scenario on moto (uploads, replays, correction, read-back)
infra/template.yaml   AWS SAM template (reference, not deployed by CI)
tests/                unit tests (events, transform) + moto integration tests (handler, simulation)
```

## What I'd do next

- Put **SQS between S3 and Lambda** for batching, back-pressure and partial-batch failure reporting.
- Register the curated prefix as a **Glue table** (partition projection on `order_date`) and query it from Athena.
- Swap the fixed FX rates for a daily ECB reference table, joined on order date.
- Move the manifest to a **DynamoDB conditional write**, which closes the race when two concurrent invocations handle the same object.
- Emit CloudWatch embedded-metric-format metrics (reject rate per store) with an alarm on spikes.
- Run the handler in the real Lambda runtime with `sam local invoke` or LocalStack as an extra CI stage.

## Interview notes

- **Why moto?** It patches botocore, so the *real* boto3 calls run against an in-memory S3. The tests check actual behaviour (keys written, objects deleted, Parquet contents) rather than whether a mock was called. The handler takes an injectable client, and the business logic in `transform.py` has no AWS dependency at all.
- **Idempotency in two layers.** Deterministic output keys mean any retry overwrites instead of duplicating. The ETag manifest, written last, turns replayed events into cheap no-ops. Keying the manifest by source object rather than by version is what makes corrected re-uploads *replace* old data, including deleting partitions that no longer apply.
- **Validate as text, reject per row.** Reading everything as strings means `12,99` becomes a labelled reject instead of a silent NaN or a crash. Quarantine files carry the original values plus a reason, so the store can fix its export. Schema drift is a different failure class, so it quarantines the whole file.
- **Partition by event time.** Late arrivals end up in the right `order_date`, which matters as soon as someone computes daily revenue. The trade-off is that one input file can touch several partitions, which is why the manifest tracks the list of outputs.
- **Known limitation.** Two truly concurrent invocations for the same object could both pass the manifest check. With deterministic keys the result is still correct, just with duplicated work, and a DynamoDB conditional put would close the gap.

## License

MIT, see [LICENSE](LICENSE).
