# customer-churn-survival-analysis

**When** do subscribers churn, **who** churns faster, and **what is each customer still worth?** —
Kaplan-Meier and log-rank implemented from scratch, Cox proportional hazards, parametric AFT models
and a survival-based customer lifetime value (CLV).

![CI](https://github.com/SurajKumarrrrr/customer-churn-survival-analysis/actions/workflows/ci.yml/badge.svg)

> **Data note:** all data is **synthetic**, produced by a seeded generator with a known
> Weibull proportional-hazards churn process. The numbers below show that the method works and
> recovers the truth; they are **not** findings about any real company or market.

## Problem

A classic churn classifier answers "will this customer churn in the next 30 days?" and throws
away two things a subscription business cares about:

1. **Censoring** – most customers have *not churned yet*. Labelling them "0" or dropping them
   biases every rate you compute.
2. **Timing** – revenue depends on *how long* a customer stays, not just whether they leave.

Survival analysis handles both, and the survival curve plugs straight into a CLV formula.

## Approach

```mermaid
flowchart LR
    G[Seeded generator<br/>Weibull PH, staggered signups,<br/>cutoff = right censoring] --> D[(customers.csv)]
    D --> KM[Kaplan-Meier + Greenwood CI<br/>log-rank test<br/><i>own NumPy implementation</i>]
    D --> S{train / test split}
    S --> COX[Cox PH<br/>hazard ratios, Schoenfeld PH test]
    COX --> EV[Test C-index<br/>12-month calibration by risk quintile]
    S --> AFT[Weibull / log-normal / log-logistic AFT<br/>select by AIC]
    AFT --> CLV[Conditional survival S a+m / S a<br/>→ discounted 36-month CLV]
    KM & EV & CLV --> R[reports/: metrics.json, summary.md, PNGs, CSVs]
```

| Step | Why |
|---|---|
| **Kaplan-Meier (own code)** | Model-free view of retention; written from scratch (risk sets, Greenwood log-log CI, RMST) and unit-tested against `lifelines` to 1e-12. |
| **Log-rank test (own code)** | K-group test with the full hypergeometric covariance matrix; matches `lifelines.multivariate_logrank_test`. |
| **Cox PH** | Adjusted hazard ratios for plan, contract, channel, support tickets and age. Because the data is synthetic, every estimate is compared with the *true* HR. |
| **PH assumption** | Schoenfeld-residual test per covariate – a Cox model is only interpretable if hazards are proportional. |
| **Held-out evaluation** | Harrell's C-index on 25 % unseen customers, plus calibration: predicted S(12) vs Kaplan-Meier S(12) per predicted-risk quintile. |
| **Parametric AFT** | Cox has no baseline hazard beyond the longest observed tenure (~30 months), so a 36-month CLV for a 2-year customer needs a parametric tail. Three AFT families are compared by AIC. |
| **CLV** | `CLV = Σ_m margin · fee · S(a+m)/S(a) / (1+r)^m` – conditioned on current tenure `a`, 10 % annual discount, 80 % gross margin (both configurable assumptions). |

## Results

Produced by `make run` (6,000 synthetic customers, seed 42; runtime ≈ 3 s).

**Data and retention**

| Metric | Value |
|---|---|
| Customers / churn events | 6,000 / 3,133 (47.8 % censored) |
| Median lifetime (KM) | 11.74 months |
| 12-month survival (KM) | 49.6 % |
| Restricted mean survival, 24 months | 12.89 months |

| Segment | n | Median lifetime | S(12) | Log-rank |
|---|---|---|---|---|
| Annual contract | 1,793 | 24.85 mo | 67.6 % | χ² = 323.6, p ≈ 2e-72 |
| Monthly contract | 4,207 | 8.79 mo | 42.1 % | |
| Referral | 1,210 | 20.97 mo | 63.2 % | χ² = 200.1 (2 dof), p ≈ 4e-44 |
| Organic | 2,674 | 12.94 mo | 52.1 % | |
| Paid ads | 2,116 | 7.69 mo | 38.6 % | |

![Kaplan-Meier by contract](docs/km_contract.png)

**Cox model (trained on 4,451, tested on 1,549 customers)**

| Covariate | Estimated HR [95 % CI] | True HR |
|---|---|---|
| plan_standard | 0.775 [0.708, 0.849] | 0.779 |
| plan_premium | 0.601 [0.532, 0.678] | 0.638 |
| contract_annual | 0.436 [0.393, 0.484] | 0.407 |
| channel_paid_ads | 1.447 [1.323, 1.583] | 1.419 |
| channel_referral | 0.684 [0.605, 0.773] | 0.741 |
| support_tickets_30d (per ticket) | 1.255 [1.200, 1.313] | 1.246 |
| age_decades (per 10 years) | 0.909 [0.874, 0.946] | 0.905 |

- **7/7 true hazard ratios lie inside the 95 % confidence interval.**
- **Test C-index 0.639** – and the C-index of the generator's *true* risk score on the same test
  customers is **0.639** too. The model is at the ceiling; the remaining randomness is in the
  churn process itself, not a modelling gap. (A useful reminder that a "low" C-index is not
  automatically a bad model.)
- **No PH violations** (all Schoenfeld p-values > 0.22).
- **Calibration at 12 months:** mean absolute error 0.020 between predicted and observed survival
  across risk quintiles (predicted 0.21 → 0.70 vs observed 0.24 → 0.72).

![Cox hazard ratios vs truth](docs/cox_hazard_ratios.png)

**Parametric model selection (AIC, lower is better):** Weibull 16,831 · log-logistic 16,897 ·
log-normal 17,028 → Weibull selected (correctly, since the generator is Weibull). Its test
C-index is also 0.639.

**Customer lifetime value (36 months, 10 % discount, 80 % margin)**

| Metric | Value |
|---|---|
| Active customers valued | 2,867 |
| Total expected 36-month CLV of active base | €654,426 |
| Mean CLV per active customer | €228.26 |
| Share of CLV held by the top 10 % of active customers | 23.5 % |
| Mean CLV of a *new* customer (survival-based) | €176.33 |
| Mean CLV of a new customer, naive constant-churn formula (5.8 %/month) | €156.86 |

| New customer segment | Survival CLV (€) | Naive CLV (€) |
|---|---|---|
| annual · premium | 506.10 | 299.64 |
| monthly · premium | 345.10 | 299.61 |
| annual · standard | 275.02 | 179.46 |
| monthly · standard | 172.98 | 180.19 |
| annual · basic | 136.58 | 99.59 |
| monthly · basic | 77.80 | 99.93 |

The naive "fee ÷ churn rate" style formula applies one pooled churn rate to everyone, so it
**undervalues annual-contract customers by up to 41 %** and **overvalues monthly-basic customers
by 28 %** – exactly the segments where acquisition budgets would be misallocated.

## How to run

```bash
make install   # pip install -r requirements.txt
make test      # 19 tests, no network needed
make run       # writes data/customers.csv and reports/
```

Options: `PYTHONPATH=src python -m churnsurv.pipeline --n-customers 20000 --seed 7 --out-dir reports`.

Outputs in `reports/`: `metrics.json`, `summary.md`, `cox_hazard_ratios.csv`, `ph_test.csv`,
`calibration_12m.csv`, `segment_clv.csv`, `active_customer_clv.csv` (one row per active customer
with its CLV – the hand-off to a CRM team) and the PNG figures.

## Project structure

```
src/churnsurv/
  data.py       seeded generator with known hazard ratios (ground truth)
  km.py         Kaplan-Meier, Greenwood CI, RMST, K-group log-rank (NumPy/SciPy only)
  models.py     encoding, Cox PH, PH test, C-index, calibration, AFT selection by AIC
  clv.py        conditional survival matrix, discounted CLV, naive baseline, segment table
  plots.py      KM curves, hazard-ratio forest plot, calibration plot
  pipeline.py   end-to-end CLI that writes reports/
tests/
  test_km.py           hand-computed example + parity with lifelines
  test_models_clv.py   HR recovery, calibration, AIC choice, CLV maths, end-to-end run
docs/                  figures used in this README
```

## What I'd do next

- **Time-varying covariates** (monthly usage, tickets per month) with `CoxTimeVaryingFitter`
  and a long-format "customer-month" table built in SQL.
- **Contract-renewal effects:** annual customers really churn at renewal dates – a piecewise
  baseline or a discrete-time model would capture the spikes that a smooth Weibull cannot.
- **Integrated Brier score** and time-dependent AUC as extra evaluation metrics.
- **Competing risks** (voluntary cancel vs payment failure) with Aalen-Johansen / Fine-Gray.
- Run on a real public dataset (e.g. the IBM Telco churn data, which has tenure + churn flag).

## Interview notes

- **Why survival instead of a classifier?** Nearly half the customers are still active at the
  snapshot date. Survival models use their partial information (right censoring) instead of
  mislabelling them, and they predict *time*, which is what revenue depends on.
- **Why write Kaplan-Meier and log-rank myself?** To show I understand risk sets, ties and
  Greenwood variance – and the tests prove parity with `lifelines`, so production code can still
  use the library.
- **Synthetic data as a test harness:** because the true hazard ratios are known, I could check
  that the Cox model recovers them (7/7 inside the CI) and that the test C-index (0.639) equals
  the oracle ceiling – something you can never verify on real data.
- **Cox for explanation, Weibull for CLV:** Cox is semi-parametric and leaves the baseline
  undefined beyond observed follow-up; for a 36-month value of a customer who is already 2 years
  in you need a parametric tail. AIC picked the right family.
- **Business impact:** the pooled-churn CLV formula mis-values segments by 28–41 %; conditioning
  on tenure also matters because with a decreasing hazard, long-tenured customers are worth more
  than new ones.
