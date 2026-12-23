# inventory-optimization-simulation

Safety stock and reorder points for 40 SKUs, set three ways (textbook formula, loss-function formula, Monte Carlo optimisation) and then checked against a vectorised simulation and a backtest on a held-out year of demand.

[![CI](https://github.com/SurajKumarrrrr/inventory-optimization-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/inventory-optimization-simulation/actions/workflows/ci.yml)

> **All data in this project is synthetic** (seeded NumPy generator). The numbers below describe how the methods behave on this generated data. They are not facts about any real company or market.

## Problem

Every replenishment system needs two numbers per SKU: **when** to reorder (reorder point `s`) and **how much** (order quantity `Q`). Too low and you lose sales. Too high and working capital sits on the shelf. The usual approach is a spreadsheet formula with a z-value from a normal table, applied to every item in the same way.

Common problems with that approach:

- The service target in a contract is usually a **fill rate** (share of demand served from stock), but the formula used is often the one for a **cycle service level** (chance of no stockout per cycle). These are different things.
- The formulas assume normal lead-time demand and that inventory hits `s` exactly. Neither holds for slow-moving, intermittent or lumpy items, or for a system that reviews stock once a day.
- Nobody checks afterwards whether the target was actually reached.

This project measures how large these effects are and replaces "trust the formula" with "simulate, then verify on data the policy has not seen".

## Approach

```mermaid
flowchart LR
    G[data.py<br/>40 SKUs, 2 years daily demand<br/>4 demand patterns] --> T[Year 1<br/>estimation]
    G --> H[Year 2<br/>held out]
    T --> C[classify.py<br/>ABC by value<br/>Syntetos-Boylan by pattern]
    C --> P[policy.py<br/>EOQ, lead-time demand,<br/>z / loss function, undershoot]
    T --> S[simulate.py<br/>weekday bootstrap +<br/>random lead times]
    P --> E
    S --> O[optimize.py<br/>min s per Q meeting target<br/>with 95% confidence]
    O --> E[Evaluate every policy]
    S -->|fresh random numbers| E
    H -->|replay actual demand| E
    E --> R[reports/<br/>summary.md, results.csv]
```

**Data.** A seeded generator creates 40 SKUs with costs, ordering costs and lead times of 3–14 days with 10–30% variation. It also creates two years of daily demand in four patterns: smooth (Poisson), erratic (over-dispersed negative binomial), intermittent (rare, small orders) and lumpy (rare, highly variable orders), all with a weekly cycle. Holding cost is 25% of unit cost per year.

**Classification.**
- ABC on annual demand value (80/95% cumulative-share cut-offs). The fill-rate target comes from the ABC class: A 98%, B 95%, C 90%.
- Syntetos-Boylan classification on ADI (average demand interval) and CV² of non-zero sizes (cut-offs 1.32 / 0.49).

**Four policies per SKU** (all `(s, Q)` with daily review and backorders):

| policy | `Q` | `s` |
|---|---|---|
| `naive_csl` | EOQ | `μ_L + Φ⁻¹(target)·σ_L`: the fill-rate target misused as a cycle service level |
| `loss_function` | EOQ | `μ_L + z·σ_L` with `σ_L·G(z) = (1−β)·Q` (standard normal loss function) |
| `loss_undershoot` | EOQ | as above, plus the expected undershoot `E[D²] / 2E[D]` that daily review causes |
| `simulation_opt` | best of 0.5–3 × EOQ | smallest `s` whose simulated fill rate meets the target at the one-sided 95% confidence bound. The `(s, Q)` pair with the lowest holding + ordering cost wins |

`σ_L = sqrt(L̄·σ_d² + d̄²·σ_L²)` includes lead-time variability.

**Simulation.** `simulate.py` runs all replications at once as NumPy arrays. The only Python loop is over days, so one SKU-policy evaluation (300 replications × 421 days) takes a few milliseconds. Demand is resampled from year 1 with a **weekday-matched bootstrap**, so it keeps the weekly pattern and the real (non-normal) distribution. Lead times are drawn per order. Demand and lead times are sampled before the run, so all policies are compared on the same **common random numbers**. This makes the fill rate monotone in `s`, which is what lets the optimiser use bisection. The optimiser tunes on one sample. All policies are then graded on a **fresh** sample (so the optimiser is not graded on its own training data) and on the **actual year-2 demand** (50 lead-time draws).

## Results

Output of `make run` (40 SKUs, 300 replications, seed 42, 56-day warm-up; ~13 s on a 2-vCPU container; 2,074 simulations inside the optimiser). The classifier put 14 SKUs in smooth, 7 erratic, 13 intermittent and 6 lumpy, agreeing with the generator on 100% of SKUs. ABC: 13 A, 9 B, 18 C.

**Monte Carlo evaluation (fresh random numbers)**

| policy | SKUs meeting target | within 1 pp | mean fill rate | avg inventory value | holding + ordering cost / yr |
|---|---|---|---|---|---|
| naive_csl | 100.0% | 100.0% | 99.1% | 201,185 | 86,750 |
| loss_function | 0.0% | 27.5% | 91.8% | 148,281 | 73,524 |
| loss_undershoot | 80.0% | 97.5% | 94.3% | 159,525 | 76,335 |
| simulation_opt | **90.0%** | **100.0%** | 94.1% | 163,338 | 76,403 |

**Backtest on held-out year 2 (actual demand)**

| policy | SKUs meeting target | within 1 pp | mean fill rate | avg inventory value | holding + ordering cost / yr |
|---|---|---|---|---|---|
| naive_csl | 100.0% | 100.0% | 99.1% | 201,386 | 86,158 |
| loss_function | 20.0% | 45.0% | 91.9% | 148,580 | 72,957 |
| loss_undershoot | 62.5% | 82.5% | 94.4% | 159,816 | 75,766 |
| simulation_opt | 55.0% | 72.5% | 93.7% | 163,192 | 75,785 |

**Mean fill rate minus target, percentage points (Monte Carlo)**

| demand class | naive_csl | loss_function | loss_undershoot | simulation_opt |
|---|---|---|---|---|
| smooth (n=14) | +2.40 | −1.12 | +0.09 | +0.12 |
| erratic (n=7) | +3.56 | −1.58 | +0.03 | +0.25 |
| intermittent (n=13) | +9.35 | −1.25 | +1.42 | +0.65 |
| lumpy (n=6) | +5.79 | **−6.02** | +0.37 | +0.30 |

What the numbers say:

- **Treating a fill-rate target as a cycle service level is expensive.** `naive_csl` meets every target, but it over-delivers by 2.4–9.4 pp. It holds 23% more inventory value than `simulation_opt` (201k vs 163k), and its yearly cost is 13.5% higher (86.7k vs 76.4k). Intermittent items are over-served the most.
- **The "correct" textbook formula misses every target.** `loss_function` was below target for all 40 SKUs in simulation. The main cause is **undershoot**: with daily review, the position falls *below* `s` before an order goes out, and the formula assumes it hits `s` exactly. The miss is largest on lumpy items (−6.0 pp), where one large order can push the position far below `s`. Adding the expected undershoot moves smooth items from −1.12 to +0.09 pp and lumpy items from −6.02 to +0.37 pp.
- **The undershoot correction recovers most of the gap; simulation closes the rest.** `loss_undershoot` costs about the same as `simulation_opt` (76.3k vs 76.4k) but misses on 8 of 40 SKUs and over-serves intermittent items by 1.4 pp. `simulation_opt` is within 1 pp on all 40 SKUs, with a confidence margin built in. For 7 of 40 SKUs it picked a larger order quantity (1.5 × EOQ), trading higher cycle stock for fewer orders.
- **A one-year backtest is noisy, and the simulation predicts that noise.** On a single year of real demand, a policy tuned to the *mean* target misses on many SKUs (`simulation_opt` met the target for 55% of them, 72.5% within 1 pp). That is expected, not a bug. The backtest fill rate was at or above the simulated 5th percentile for 95.0% of SKUs (`simulation_opt`), which is what a well-calibrated simulation should give. If the business requirement is "meet the target in 95% of years", the constraint has to be on that percentile, not on the mean (see next steps).

## How to run

```bash
make install     # pip install -r requirements.txt
make test        # 23 pytest tests, ~3 s
make run         # full study, writes reports/summary.md, reports/results.csv, reports/skus.csv

# other sizes / seeds
PYTHONPATH=src python -m invsim.pipeline --n-skus 100 --reps 500 --seed 7
```

## Project structure

```
src/invsim/
  data.py        seeded SKU catalogue + daily demand in 4 patterns
  classify.py    ABC (value) and Syntetos-Boylan (ADI / CV²) classification
  policy.py      EOQ, lead-time demand, normal loss function, z for fill rate, undershoot
  simulate.py    vectorised (s, Q) simulation, weekday bootstrap, common random numbers
  optimize.py    bracket + bisection for minimal s, grid over Q, confidence-bound constraint
  pipeline.py    train/test split, evaluation, backtest, calibration, markdown report
tests/           23 tests: hand-checked deterministic cases, formula values, monotonicity,
                 search correctness, classifier recovery, small end-to-end run
```

## What I'd do next

- Add a chance constraint ("P(yearly fill rate ≥ target) ≥ 95%") using the simulated percentile instead of the mean. The simulation already reports `fill_rate_p05`.
- Add lost-sales mode (retail) next to backorders (B2B), and periodic review `(R, s, S)` for suppliers with fixed order days.
- Croston / SBA forecasts for intermittent items, so `s` follows a forecast and not a stationary history.
- Joint optimisation under a budget or warehouse-capacity constraint (Lagrangian over SKUs).
- Load real demand, e.g. the M5 (Walmart) dataset, through a `scripts/download_data.py`.

## Interview notes

- **Fill rate vs cycle service level.** They answer different questions: "how much demand is served from stock" vs "how often do we not run out". Mixing them up here cost 23% extra inventory value while meeting every target. I'd ask a planner which one is meant before touching any formula.
- **Why simulate when there is a formula?** The formula has assumptions (normal lead-time demand, inventory hitting `s` exactly) that I measured here as costing 1 to 6 pp of fill rate. The undershoot correction is the cheap fix, and the simulation is how I found out it was needed and where it over-serves (intermittent items, +1.4 pp). The simulation uses the empirical demand distribution and real lead-time variation, so it is the referee. I still use the formula as the starting point of the search.
- **Common random numbers.** Every policy sees the same demand and lead-time draws. That removes most of the noise from comparisons and makes fill rate monotone in `s`, so a bisection search is valid. Then I evaluate on *fresh* draws so the optimiser is not graded on its own sample.
- **Vectorisation.** Replications are a NumPy axis, so 300 replications cost about the same as one Python loop over 421 days. That is why ~2,000 simulations finish in seconds without numba or C.
- **Honest validation.** Parameters come from year 1 only, and year 2 is replayed as a backtest. The single-year misses are explained by the calibration check (95% of SKUs above the simulated P5), not hidden.
