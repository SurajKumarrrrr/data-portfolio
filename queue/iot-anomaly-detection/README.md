# iot-anomaly-detection

Anomaly detection for CNC machine sensor data (temperature, vibration, hydraulic pressure, spindle speed): seasonality-aware rolling z-scores, an Isolation Forest and a rule-based sensor-health check, evaluated the way a maintenance team would judge them.

[![CI](https://github.com/SurajKumarrrrr/iot-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/iot-anomaly-detection/actions/workflows/ci.yml)

> **Data note:** all sensor data in this repo is **synthetic**, produced by a seeded generator
> (`src/iot_anomaly/generate.py`). It is shaped to look plausible (two-shift schedule, thermal
> inertia, machine-to-machine differences) but is not calibrated to any real machine. The
> numbers below describe how the detectors behave on this simulation, not real-world fault rates.

## Problem

In an Industrie 4.0 setting, a plant streams readings from every machine every few minutes.
Maintenance wants to hear about **incidents** (a failing bearing, a hydraulic leak, a dead sensor)
early, without being paged every shift change. Two things make this harder than it sounds:

1. **Strong seasonality.** Signals jump when a shift starts at 06:00 and drop at 22:00, and
   weekends look different. A fixed threshold either misses faults or fires twice a day.
2. **Different fault shapes.** A vibration spike, a slow 6–12 h drift, a frozen sensor and a
   pressure level drop need different detectors. A frozen sensor reports a perfectly *normal*
   value, so no threshold on the value itself can catch it.

## Approach

```mermaid
flowchart LR
    G[Seeded generator<br/>6 machines x 21 days<br/>5-min readings + labelled faults] --> S[Chronological split<br/>train: days 1-7<br/>test: days 8-21]
    S --> B[SeasonalBaseline<br/>15-min x weekday/weekend profile<br/>robust scales, fitted on train only]
    B --> Z[Rolling z-score<br/>residual vs trailing 6 h]
    B --> F[Features: residual z, jump z,<br/>log rolling-std ratio] --> I[Isolation Forest<br/>threshold = 99.5% train quantile]
    S --> L[Flatline rule<br/>value unchanged >= 30 min]
    Z & I & L --> E[OR-ensemble]
    E --> A[Group flags into alerts<br/>gap <= 30 min]
    A --> M[Event recall, detection delay,<br/>false alerts per machine-day]
```

- **Synthetic fleet** – 6 machines, 21 days, 5-minute readings (36,288 rows). Normal behaviour
  follows a weekday two-shift schedule with lighter weekend shifts. Four labelled fault types are
  injected: `spike` (1–3 readings), `drift` (bearing wear, 6–12 h ramp in vibration and temperature),
  `stuck` (one sensor frozen 2–4 h), `pressure_drop` (hydraulic leak, 1–2 h). One fault per
  machine in the training week (realistic contamination), four per machine in the test period.
- **Seasonal baseline** – per machine and sensor, the median value per 15-minute slot of the day
  (weekday vs weekend) from the training week. Detectors work on the residual. Scales use the
  median and MAD so the training faults do not inflate them.
- **Rolling z-score** – |residual − trailing mean| / trailing std over 6 h, shifted by one reading
  so the current value never contributes to its own baseline (no look-ahead; a test checks this).
- **Isolation Forest** – 12 features (3 per sensor): robust residual z, first-difference z and
  log ratio of 1-hour rolling std to its usual value. The threshold is the 99.5th percentile of
  *training* scores, so it is set by an alert budget, not by peeking at labels.
- **Flatline rule** – a sensor value unchanged for ≥ 6 readings (30 min). Analogue signals always
  carry noise, so a perfectly flat line means a dead sensor or a frozen PLC tag.
- **Evaluation** – flagged readings within 30 min of each other are merged into one alert. The
  headline metrics are event-level: was the incident caught, how late, and how many alerts
  were false. Point-level F1 and PR-AUC are reported for completeness.

## Results

Produced by `make run` (`iot-anomaly --out reports --plot-machine M03`, seed 42). Test period:
14 days × 6 machines = 84 machine-days, 24,192 readings, 24 incidents (4.0% of test readings
are inside an incident).

| Detector | Event recall | Median delay (min) | False alerts / machine-day | Alert precision | Point F1 | PR-AUC |
|---|---|---|---|---|---|---|
| rolling_zscore | 54% | 0 | 0.06 | 72% | 0.06 | 0.14 |
| isolation_forest | 46% | 170 | 0.68 | 26% | 0.11 | 0.25 |
| flatline | 25% | 20 | 0.00 | 100% | 0.30 | 0.23 |
| **ensemble** | **100%** | **10** | 0.71 | 35% | 0.38 | 0.49 |

Event recall by fault type (6 incidents each):

| Detector | drift | pressure_drop | spike | stuck |
|---|---|---|---|---|
| rolling_zscore | 0% | 100% | 100% | 17% |
| isolation_forest | 100% | 17% | 50% | 17% |
| flatline | 0% | 0% | 0% | 100% |
| ensemble | 100% | 100% | 100% | 100% |

Ensemble detection delay by type (median): spike 0 min, pressure drop 0 min, stuck 20 min
(by design: 6 identical readings), drift 330 min. The ensemble raised 93 alerts over the test period.

What this shows on the simulated data:

- **No single detector covers every fault type.** The rolling z-score catches abrupt changes
  (spikes, pressure drops) with very few false alarms but is blind to slow drift, because the
  trailing window adapts to it. The Isolation Forest catches every drift, since its residual
  features compare against the fixed training baseline, but it misses most short faults. The
  flatline rule is the only reliable way to catch frozen sensors.
- **Seasonality handling matters most.** With hourly profile slots the rolling z-score produced
  1.48 false alerts per machine-day, nearly all at 06:00/22:00 temperature ramps. Moving to
  15-minute slots cut that to 0.06.
- **Point metrics understate usefulness.** The ensemble's point F1 is only 0.38 because most
  readings of a 10-hour drift are never flagged, yet every drift incident raised an alert.
- **The remaining false alarms come from the Isolation Forest** (0.68 of the 0.71 per
  machine-day), mostly at shift transitions. That is roughly what a 0.5% training quantile
  allows, so it is an alert-budget decision, not a bug.

![M03 test period](docs/M03_test.png)

*Machine M03, test period (synthetic). Shaded spans are injected incidents; red dots are
ensemble alerts.*

## How to run

```bash
make install        # pip install -e ".[dev]"
make test           # pytest (29 tests, ~99% line coverage)
make run            # writes reports/metrics.json, comparison.md, alerts/events CSV, M03 plot

# options
iot-anomaly --machines 10 --days 28 --train-days 7 --seed 1 --out reports
iot-anomaly --export-data data/   # also dump readings.csv / events.csv
```

Requires Python 3.11+. Runs offline in about 5 seconds.

## Project structure

```
src/iot_anomaly/
  generate.py    seeded fleet simulator + fault injection + ground-truth event table
  features.py    SeasonalBaseline: 15-min profile, robust scales, IF feature matrix
  detectors.py   RollingZScore, IsolationForest, Flatline, Ensemble (fit/score/predict)
  evaluate.py    point metrics, alert grouping, event recall / delay / false-alarm rate
  pipeline.py    time split -> fit -> score -> evaluate -> reports
  plot.py        per-machine diagnostic plot
  cli.py         `iot-anomaly` entry point
tests/           29 pytest tests (generator invariants, no look-ahead, metrics, end-to-end)
docs/            plot from the run above
```

## What I'd do next

- **Load-conditioned baseline**: model expected temperature/vibration from spindle load
  (regression on rpm) instead of clock time, so irregular shifts and downtime do not cause alarms.
- **Drift-specific detector**: CUSUM or EWMA control chart on the vibration residual to
  bring drift detection forward from ~5 h towards the start of the ramp.
- **Threshold tuning against an alert budget**, e.g. "≤ 1 false alert per machine per week",
  with a sweep plot of event recall vs false alarms.
- **Streaming deployment**: the z-score and flatline detectors only need a trailing buffer per
  sensor, so they could run in a Kafka consumer or as a Flink/Spark Structured Streaming job.
- Validate on a real public dataset (e.g. NASA bearing or SKAB) to check the simulator's
  assumptions.

## Interview notes

- **Why a chronological split and train-only statistics?** In production you only have the past.
  Fitting the seasonal profile, scales and IF thresholds on the training week, and testing for
  look-ahead explicitly, keeps the reported numbers honest.
- **Why event-level metrics?** Maintenance acts on incidents, not readings. Event recall,
  detection delay and false alerts per machine-day are numbers a plant manager can weigh
  against downtime costs. Point F1 (0.38) would have undersold a detector that caught 24/24 incidents.
- **Why combine a simple rule with ML?** Each detector has a blind spot that follows from how it
  works: trailing windows adapt to drift, Isolation Forest rarely isolates on one extreme
  feature out of 12, and no value-based method sees a frozen sensor. The OR-ensemble covers all
  four fault types, and every alert can still be traced to the detector that raised it.
- **How were thresholds chosen without labels?** z = 5 by convention, the IF at the 99.5%
  training quantile (an expected false-positive budget), flatline at 30 min. Labels were only
  used for evaluation, which matches the real situation where fault labels are scarce.
- **Biggest lever found:** seasonal granularity. Going from hourly to 15-minute profile slots cut
  z-score false alarms by about 25× (1.48 → 0.06 per machine-day).
