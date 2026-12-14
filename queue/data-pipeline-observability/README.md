# data-pipeline-observability

Lightweight observability for batch data pipelines: record run metadata, check schedule, status, freshness, volume and duration, and send deduplicated webhook alerts. Pure Python standard library, no runtime dependencies.

[![CI](https://github.com/SurajKumarrrrr/data-pipeline-observability/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/data-pipeline-observability/actions/workflows/ci.yml)

## Problem

Most pipeline incidents are silent. The job "succeeds" with 40% of the usual rows, starts four hours late, or never runs because the scheduler hiccuped, and the first person to notice is a stakeholder looking at a stale dashboard. Tools like Monte Carlo, Elementary or dbt source freshness solve this at scale. This project rebuilds the core ideas in a small codebase so each design decision is visible and testable:

1. **What do we record?** A run log per pipeline (start, finish, status, rows written, error).
2. **What do we check?** Five checks, one operational question each.
3. **How do we alert without causing alert fatigue?** Stateful deduplication, escalation and resolve messages.
4. **How do we know the checks work?** Replay them over a labelled incident history and measure recall, time-to-detect and false alerts.

## Approach

```mermaid
flowchart LR
    A[Pipeline code] -- "track_run() context manager" --> B[(SQLite run metadata)]
    B --> C{Checks every hour}
    C --> C1[schedule]
    C --> C2[last_run]
    C --> C3[freshness]
    C --> C4[volume]
    C --> C5[duration]
    C1 & C2 & C3 & C4 & C5 --> D[AlertManager<br/>dedup / escalate / resolve]
    D --> E[Webhook<br/>Slack / Teams / generic JSON]
    D --> F[(alert_log)]
    B --> G[Markdown health report + metrics.json]
```

| check | question | logic |
|---|---|---|
| `schedule` | Did the run start on time? | No run started within `grace_minutes` of the daily slot → FAIL |
| `last_run` | Did the latest run succeed? | Latest finished run FAILED → FAIL (includes error message) |
| `freshness` | How old is the newest loaded data? | Age of last successful load vs. warn/fail hours (like `dbt source freshness`) |
| `volume` | Is the row count plausible? | Robust z-score (median/MAD) vs. same-weekday history, **and** at least 15% relative change |
| `duration` | Is the run unusually slow or stuck? | Runtime vs. median of recent runs; also flags runs that are *still running* past 3x |

Design details:

- **Instrumentation is one `with` block.** `track_run()` records start/finish, captures exceptions as FAILED with the error text, and re-raises.
- **As-of reads.** Every store query takes an `as_of` timestamp. Runs that started later are invisible, and runs that finished later appear as RUNNING. The same check code therefore runs live (via cron) or replays history hour by hour for evaluation.
- **Alert state machine.** One state per `(pipeline, check)`: a new problem fires once, an ongoing problem stays quiet until a 24h cooldown passes or it escalates WARN → FAIL, and recovery sends one RESOLVED message.
- **Webhook delivery** retries 5xx/429/network errors with exponential backoff and gives up immediately on other 4xx errors. It is tested against a real local HTTP server.
- **Config in TOML** (`config/pipelines.toml`), loaded with the stdlib `tomllib` into frozen dataclasses.

### Instrumenting a pipeline

```python
from pipeobs.store import MetadataStore
from pipeobs.tracker import track_run

store = MetadataStore("data/obs.db")
with track_run(store, "orders_daily") as run:
    df = extract()
    load(df)
    run.rows_written = len(df)
```

Then schedule `python -m pipeobs check --db data/obs.db` (cron, Airflow, GitHub Actions). It exits with code 1 if any check FAILs, so it can also gate a deployment.

## Results

> **The data is synthetic.** Real run logs with ground-truth incident labels are not public, so `pipeobs.simulate` generates 90 days of runs for three daily pipelines (`orders_daily` with a weekend dip and growth, `web_events` with a weekend peak, `customers_snapshot` slowly growing). It injects 30 labelled incidents (2 of each kind per pipeline: volume drop to 40%, volume spike to 250%, failure, start delayed 6–9h, 5x slower run) after a 35-day warm-up, using seed 42. The numbers below measure how well the checks find *these* injected incidents. They are not claims about any real system.

Output of `make run`: checks replayed every hour over days 35–90, which is 19,815 check evaluations.

| metric | value |
|---|---|
| Incidents detected | **30 / 30** |
| Median time to detect | **1.0 h** (the replay checks hourly, so this is the floor) |
| Notifications fired | 55, of which 2 were false (precision **0.964**) |
| Resolved notifications | 43 |
| Non-OK check results → notifications | 830 → 55 (**93% less noise** from dedup) |

| incident kind | detected | median TTD (h) | first check to fire |
|---|---|---|---|
| failure | 6/6 | 1.0 | last_run x6 |
| late | 6/6 | 1.0 | schedule x6 |
| slow | 6/6 | 1.0 | duration x6 |
| volume_drop | 6/6 | 1.0 | volume x6 |
| volume_spike | 6/6 | 0.75 | volume x6 |

Each incident kind is caught first by the check designed for it. `freshness` still fires as a backstop for failures and late runs, which is why there are more notifications than incidents.

**Volume-scoring ablation.** One decision per successful load after warm-up, 12 labelled volume incidents:

| method | TP | FP | FN | precision | recall |
|---|---|---|---|---|---|
| robust_z + same weekday + 15% floor (default) | 12 | 2 | 0 | 0.857 | 1.0 |
| robust_z + same weekday, no floor | 12 | 6 | 0 | 0.667 | 1.0 |
| robust_z + 15% floor, all days | 12 | 17 | 0 | 0.414 | 1.0 |
| static ±30% vs mean, all days | 12 | 12 | 0 | 0.5 | 1.0 |

All four methods catch the large injected anomalies. They differ in false positives:

- Ignoring weekday seasonality is the biggest source of noise: `orders_daily` weekends are about 40% below weekdays.
- Without a minimum relative change, a z-score computed on ~8 same-weekday points flags harmless ±5% wobbles once MAD happens to be small.
- The 2 remaining false positives are organic growth. Over an 8-week lookback a growing table drifts more than 15% above its median, which is a known weakness of a median baseline without trend.

Across seeds 1–5 the default config detected 30/30 incidents every time, with 0–2 false notifications per run.

## How to run

```bash
make install   # pip install -e ".[dev]"
make test      # 39 tests
make run       # simulate + replay + score -> reports/health_report.md, reports/metrics.json
make check     # one live-style check against the demo DB (exit 1 on FAIL)

# send real alerts (Slack-compatible incoming webhook)
PIPEOBS_WEBHOOK_URL=https://hooks.slack.com/services/... python -m pipeobs check --db data/obs.db
```

Requires Python 3.11+. The tests and the demo run fully offline.

## Project structure

```
config/pipelines.toml      per-pipeline schedule / thresholds
src/pipeobs/
  models.py                Run, CheckResult, RunStatus, Severity
  store.py                 SQLite run metadata + alert state, as-of reads
  tracker.py               track_run() instrumentation context manager
  config.py                TOML -> frozen dataclasses
  checks.py                schedule, last_run, freshness, volume, duration
  alerting.py              AlertManager (dedup/escalate/resolve), WebhookNotifier
  simulate.py              deterministic synthetic history with labelled incidents
  evaluate.py              hourly replay, incident scoring, volume ablation
  report.py                Markdown health report + metrics JSON
  cli.py                   `pipeobs demo` and `pipeobs check`
tests/                     pytest suite (store, tracker, checks, alerting incl. HTTP, end-to-end)
```

## What I'd do next

- Add a trend-aware volume baseline (for example, the median of week-over-week ratios, or STL decomposition) to remove the growth-driven false positives.
- Support cron expressions and multiple runs per day in the schedule check, possibly by reading schedules from Airflow DAG metadata.
- Add Postgres as a metadata backend and export metrics in Prometheus format for Grafana dashboards.
- Add column-level checks (null rate, distinct count) next to the table-level volume check.
- Route alerts by owner or severity (for example, FAIL pages on-call, WARN goes to a channel).

## Interview notes

- **Why five narrow checks instead of one anomaly score?** Each check maps to a failure mode and a fix (scheduler vs. source vs. data). The evaluation shows that each incident kind is caught first by its own check, so the alert already tells the on-call engineer where to look.
- **Robust statistics plus a materiality floor.** Median/MAD is not dragged around by last week's incident, and the 15% floor separates "statistically unusual" from "worth waking someone up". The ablation quantifies both choices: false positives fall from 17 to 2.
- **As-of reads make monitoring testable.** The same code runs live and in replay, so thresholds can be tuned on history before deployment instead of being guessed.
- **Alert fatigue is a design goal.** The state machine (fire once, escalate, cooldown, resolve) turned 830 non-OK results into 55 notifications without losing any incident.
- **Honest evaluation.** The data is synthetic and labelled, and the README states that. The 2 remaining false positives have a known cause (trend) and a planned fix.
