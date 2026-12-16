# ml-drift-monitoring

Batch monitoring for a production ML model: detects **data drift** (PSI + KS / chi²), **prediction drift**
and **delayed-label performance decay**, with a configurable alert policy and a CLI that can gate a pipeline.

[![CI](https://github.com/SurajKumarrrrr/ml-drift-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/ml-drift-monitoring/actions/workflows/ci.yml)

> **All data in this repo is synthetic** (deterministic generator, fixed seed). The drift is injected on
> purpose so the monitor has something to find. None of the numbers below are real-world credit statistics.

## Problem

A credit-default model is trained once and then scores new applications every week. The world moves:
incomes rise, a marketing partner suddenly sends a lot of traffic, customers get more stretched. The
ground truth (did the customer default?) only arrives **weeks later**, so waiting for AUC to drop means
reacting a month too late. The team needs a monitor that

* flags meaningful shifts in inputs and in the score distribution **as soon as a batch arrives**,
* does **not** page someone for statistically significant but irrelevant wiggles,
* checks real performance and calibration once labels arrive,
* produces something a scheduler can act on (JSON, alert log, non-zero exit code).

## Approach

```mermaid
flowchart LR
    R[Reference window<br/>training data] --> M[Train model<br/>LogReg pipeline]
    R --> P[ReferenceProfile<br/>quantile bins, category shares,<br/>KS sample, score dist, baseline AUC]
    M --> P
    B[Weekly batch] --> S[Score batch]
    S --> D{DriftMonitor}
    B --> D
    P --> D
    L[Labels of week t-4] --> PF[Performance check<br/>AUC, Brier, calibration gap]
    PF --> D
    D --> O[batches/*.json<br/>alerts.jsonl<br/>drift_report.md<br/>exit code]
```

* **Profile, not raw data.** The reference window is reduced to a small `profile.json` (bin edges and
  shares, category shares, a 2 000-value subsample for KS, the holdout score distribution, baseline
  AUC). Monitoring jobs never need access to the training set, and the profile is versioned with the model.
* **Metrics.** PSI with reference-quantile bins (open outer bins, epsilon for empty bins) for numeric
  features and scores; PSI over category shares for categoricals, with categories never seen in training
  pooled into `__other__` and named in the report. KS two-sample test (numeric) and chi² test of
  homogeneity (categorical).
* **Alert policy** (`config/thresholds.toml`): PSI decides *how bad* (warn ≥ 0.10, alert ≥ 0.25;
  stricter 0.10 / 0.20 for the score), the test only confirms it is not noise (p below a
  Bonferroni-adjusted alpha). Both must hold.
* **Delayed labels.** Each week the monitor also evaluates the labels that just matured (week *t − 4*)
  against the scores the model produced back then: AUC floor, AUC drop vs. baseline, calibration gap.
* **Scenario** (synthetic): income +2.5 %/week from week 5, partner channel 5 % → 30 % in week 8,
  new channel `comparison_portal` in week 11, higher credit utilisation from week 10, and concept drift
  (partner applicants default more often) from week 8. `age`, `num_late_payments`, `employment_type`
  stay stable as negative controls.

## Results

Produced by `make run` (seed 42, 20 000 reference rows, 12 weekly batches × 3 000 rows) and
`make false-alarms`. Synthetic data, so these numbers show how the *monitor* behaves, not facts about credit markets.

Baseline holdout AUC of the monitored model: **0.750**. Effective significance level: p < 0.0014
(0.01 / 7 checks).

PSI per check and week (⚠️ warn, 🔴 alert):

| check | W01 | W04 | W07 | W08 | W09 | W10 | W11 | W12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| age | 0.001 | 0.003 | 0.004 | 0.005 | 0.008 | 0.005 | 0.003 | 0.002 |
| income | 0.003 | 0.002 | 0.041 | 0.060 | 0.089 | 0.143 ⚠️ | 0.204 ⚠️ | 0.280 🔴 |
| credit_utilization | 0.004 | 0.002 | 0.001 | 0.003 | 0.002 | 0.528 🔴 | 0.546 🔴 | 0.525 🔴 |
| num_late_payments | 0.002 | 0.001 | 0.002 | 0.002 | 0.001 | 0.001 | 0.001 | 0.003 |
| channel | 0.001 | 0.001 | 0.003 | 0.478 🔴 | 0.507 🔴 | 0.528 🔴 | 0.789 🔴 | 0.811 🔴 |
| employment_type | 0.000 | 0.002 | 0.003 | 0.001 | 0.001 | 0.001 | 0.002 | 0.001 |
| prediction_score | 0.005 | 0.005 | 0.015 | 0.006 | 0.006 | 0.174 ⚠️ | 0.152 ⚠️ | 0.128 ⚠️ |

(Weeks 2, 3, 5, 6 omitted for width; all were below 0.013 everywhere. The full table is in `reports/drift_report.md`.)

What the run shows:

* **Zero alerts in weeks 1–7**; the three stable features never fired in any week.
* **Sudden shifts are caught in the week they happen**: channel mix in week 8 (partner 5.2 % → 29.0 %,
  PSI 0.478), credit utilisation in week 10 (mean +48 %, PSI 0.528). The new `comparison_portal`
  channel is named in the week-11 report.
* **Gradual drift is caught late**: income grows from week 5 but only crosses warn in week 10 (+16.4 % mean,
  PSI 0.143) and alert in week 12 (PSI 0.280). Batch-vs-reference PSI is not built for slow creep.
* **Input drift ≠ prediction drift**: the channel shift in week 8 barely moved the score distribution
  (PSI 0.006) because the model gives that channel little weight. The score only drifted (PSI 0.174, mean
  score 0.195 → 0.267) when utilisation shifted in week 10.
* **Labels lag**: the concept drift that started in week 8 is invisible in the inputs. It shows up only in
  week 12 when week-8 labels mature: AUC is fine (0.763) but the model is **miscalibrated** (observed
  default rate 0.261 vs. mean score 0.198, gap +0.064 → warn). The channel alert gave a 4-week head start.

False-alarm study: 20 seeds × 12 weeks = 240 batches with **no** drift injected. Share of weeks in which
at least one of the 7 checks would have fired:

| policy | 3 000 rows / batch | 200 rows / batch |
|---|---:|---:|
| naive: any p < 0.05 | 27.1 % | 22.9 % |
| PSI ≥ warn only | 0.0 % | 10.4 % |
| **driftwatch (PSI + Bonferroni-gated test)** | **0.0 %** | **0.8 %** |

The p-value rule pages someone in about one stable week in four. PSI alone is fine on large batches but
noisy on small ones. Combining them keeps false alarms below 1 % at both batch sizes.

## How to run

```bash
make install        # pip install -e ".[dev]"
make test           # 38 tests
make run            # writes reports/: profile.json, batches/week_XX.json, alerts.jsonl, summary.json, drift_report.md
make false-alarms   # stable-scenario false-alarm rates at 3 000 and 200 rows per batch
```

Use it as a gate on your own data (CSV with the monitored columns, optional `score` column):

```bash
driftwatch check --profile reports/profile.json --batch new_batch.csv --fail-on alert
echo $?   # 1 if any check reached "alert" -> stop retraining / promotion in the scheduler
```

## Project structure

```
config/thresholds.toml     alert policy (PSI levels, alpha, Bonferroni, performance limits, label lag)
src/driftwatch/
  metrics.py               PSI (numeric + categorical), KS, chi², quantile binning
  profile.py               ReferenceProfile: fit from reference window, JSON round-trip
  monitor.py               DriftMonitor: per-feature, prediction and performance checks, severity policy
  data.py                  deterministic synthetic credit data + drift scenarios (incl. stable scenario)
  model.py                 scikit-learn pipeline (impute, scale, one-hot with unknown handling, LogReg)
  pipeline.py              weekly simulation with label lag, false-alarm study, output writers
  report.py                Markdown report (PSI table, performance table, findings)
  cli.py                   demo / check / false-alarms commands, --fail-on exit codes
tests/                     38 pytest tests (metrics, profile/config, monitor policy, end-to-end, CLI)
```

## What I'd do next

* Catch slow drift: compare against a rolling window and run a CUSUM / Page-Hinkley test on weekly PSI.
* Feature attribution for prediction drift (which feature moved the score?) via SHAP on drifted rows.
* Push `alerts.jsonl` to a webhook / Prometheus pushgateway and schedule the check in Airflow.
* Missing-rate and schema checks as their own severity class (currently only reported).
* Benchmark against Evidently / NannyML on the same scenario, incl. NannyML's label-free performance estimation.

## Interview notes

* **Why PSI *and* a statistical test?** With thousands of rows, KS/chi² call almost any wiggle
  significant (27 % of stable weeks would alert on p < 0.05). PSI is an effect size, but on small batches it is
  noisy (10 % false alarms at 200 rows). Requiring both, with Bonferroni over the 7 checks, gave < 1 %.
* **Why monitor inputs if performance is what matters?** Labels arrive 4 weeks late. Input drift gave a 4-week
  early warning here. It is also not enough on its own: the concept drift never showed in the inputs and was only visible
  as a calibration gap once labels matured, so both layers are needed.
* **Input drift doesn't imply prediction drift.** The channel mix moved a lot (PSI 0.48) but the score
  barely did (0.006). Prioritise by score impact, not by the number of red cells.
* **Profile as an artifact.** Monitoring needs bin edges and shares, not the training data. That avoids
  copying personal data into the monitoring job (GDPR) and versions cleanly with the model.
* **Categorical edge cases.** Unseen categories are pooled into `__other__`, named in the report and handled by
  `OneHotEncoder(handle_unknown="ignore")` in the model, so a new channel produces an alert instead of a crash.
