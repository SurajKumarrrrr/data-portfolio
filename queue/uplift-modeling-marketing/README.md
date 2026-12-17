# uplift-modeling-marketing

**Who should get the coupon?** Uplift modelling (S-, T- and X-learners) for a randomised coupon campaign, evaluated with Qini curves and turned into a profit-maximising targeting policy.

![CI](https://github.com/SurajKumarrrrr/uplift-modeling-marketing/actions/workflows/ci.yml/badge.svg)

> **Data note:** all data in this project is **synthetic**, generated deterministically (fixed seed) with a known ground-truth effect per customer. The numbers below show how the methods behave on that simulation; they are not findings about real customers.

## Problem

An online retailer sends a 5 EUR coupon to win back orders. The usual approach is a *response model*: score everyone by "probability to buy" and mail the top customers. That approach targets **sure things** (people who would buy anyway, so the coupon is pure margin loss) and can even hit **sleeping dogs** (people who react *negatively* to being contacted).

What we actually want is the **causal effect** of the coupon per customer:

```
uplift(x) = P(order | coupon, x) − P(order | no coupon, x)
```

and then a targeting rule that maximises **incremental profit**, not conversions.

## Approach

```mermaid
flowchart LR
    G[Synthetic RCT generator<br/>50k customers, 50% treated] --> S[Stratified split<br/>train 50% / val 20% / test 30%]
    S --> M[Fit learners on train<br/>S · T · X · response · random]
    M --> V[Validation:<br/>pick targeting share<br/>that maximises profit]
    M --> E[Test: Qini curve,<br/>Qini coefficient, uplift@k,<br/>decile table]
    V --> P[Test: incremental profit<br/>of the chosen policy]
    E --> R[reports/]
    P --> R
```

1. **Data** (`data.py`): a randomised controlled trial with realistic features (recency, frequency, basket size, tenure, app usage, newsletter opt-in, region). The response surface contains the four classic segments: *persuadables* (lapsing, price-sensitive), *sure things* (heavy buyers), *lost causes* (inactive > 200 days) and *sleeping dogs* (recent buyers who opted out of marketing). True `p0`, `p1` are stored but only used for evaluation.
2. **Meta-learners** (`models.py`), all on scikit-learn `HistGradientBoosting*`:
   - **S-learner** – one model with the treatment flag as a feature.
   - **T-learner** – one outcome model per arm, uplift = difference.
   - **X-learner** – imputes individual effects from the other arm's model, fits effect models, blends them with a propensity score.
   - Baselines: **response model** (ignores treatment) and **random** ranking.
3. **Evaluation** (`metrics.py`) needs no ground truth, only the RCT: Qini curve `Q(k) = Y_t(k) − Y_c(k)·N_t(k)/N_c(k)`, Qini coefficient (area above the random diagonal), uplift in the top 10 % / 30 %, and a decile table. Because the data is synthetic we can additionally check the Spearman correlation with the true uplift.
4. **Policy** (`policy.py`): per targeted customer, profit = `order × (35 % margin − 5 EUR coupon) − 0.15 EUR contact cost`, vs `order × margin` if left alone. The targeting share (0 %, 5 %, …, 100 %) is chosen on the validation split and then applied to the test split, so the reported profit is out-of-sample.

## Results

Produced by `make run` (n = 50,000, seed 42; test split = 14,999 customers). Overall conversion: 8.68 % control vs 11.57 % treated; true average effect 2.99 pp, and 17 % of customers have a *negative* true uplift.

| Model | Qini coef. | Uplift @10 % | Uplift @30 % | Spearman vs true uplift | Share targeted (chosen on val) | Test profit, RCT estimate | Test profit, ground truth |
|---|---:|---:|---:|---:|---:|---:|---:|
| S-learner | 0.00869 | 18.2 pp | 10.1 pp | 0.883 | 15 % | 1,975 EUR | 2,088 EUR |
| T-learner | 0.00784 | 19.2 pp | 9.8 pp | 0.787 | 20 % | 1,846 EUR | 2,053 EUR |
| **X-learner** | **0.00897** | **19.5 pp** | **11.0 pp** | 0.879 | 35 % | 1,838 EUR | **2,257 EUR** |
| Response model | 0.00333 | 9.2 pp | 6.5 pp | 0.419 | 0 % | 0 EUR | 0 EUR |
| Random | −0.00060 | 4.1 pp | 2.4 pp | −0.004 | 0 % | 0 EUR | 0 EUR |

Reference policies on the same test split:

| Policy | Test profit, RCT estimate | Test profit, ground truth |
|---|---:|---:|
| Coupon to everyone | −6,247 EUR | −4,482 EUR |
| Coupon to nobody | 0 EUR | 0 EUR |
| Oracle (true uplift known, targets 30.4 %) | – | 3,097 EUR |

![Qini curves](docs/qini_curves.png)

What the simulation shows:

- **Mailing everyone loses money** (−4.5k EUR on 15k customers): the coupon is wasted on sure things and annoys sleeping dogs.
- **The response model finds no profitable share at all.** Its top decile converts well in *both* arms (27 % treated vs 18 % control), so the coupon mostly subsidises orders that would have happened anyway.
- **Uplift models recover 66–73 % of the oracle profit** while contacting only 15–35 % of customers. The X-learner gets closest (72.9 %), consistent with its design for small effects.
- The X-learner's top decile has an observed uplift of 19.5 pp (true: 19.1 pp), while its bottom decile is −7.9 pp (true: −6.5 pp): it identifies who *not* to contact as well.
- The RCT-based profit estimate (no ground truth needed) ranks the policies the same way as the ground truth, which is what makes the method usable on real campaign data.

## How to run

```bash
make install   # pip install -r requirements.txt
make test      # pytest (24 tests)
make lint      # ruff
make run       # full experiment -> reports/
```

`reports/` then contains `metrics.json`, `model_comparison.md`, per-model decile tables (`deciles_*.csv`) and `qini_curves.png`. Options: `python -m uplift.pipeline --n 100000 --seed 7 --out reports`.

## Project structure

```
src/uplift/
  data.py       synthetic RCT generator with ground-truth uplift + stratified split
  models.py     S-, T-, X-learner, response-model and random baselines
  metrics.py    Qini curve / coefficient, uplift@k, decile table
  policy.py     campaign economics, observed incremental profit, share selection
  pipeline.py   end-to-end run and report writer (CLI)
tests/          pytest suite: generator, metrics (hand-computed cases), learners, policy, e2e
docs/           Qini plot used in this README
```

## What I'd do next

- Add a **DR-learner / causal forest** (e.g. EconML) and honest cross-fitting to compare against the meta-learners.
- Rank by **predicted incremental profit** instead of uplift (basket size differs per customer), and add a budget constraint.
- Bootstrap **confidence intervals** for Qini and profit; the RCT estimate per segment is noisy at 15k rows.
- Handle **observational** data (non-random targeting) with propensity-score weighting and overlap checks.
- Run the same pipeline on a public uplift dataset (e.g. Hillstrom e-mail campaign) via a download script.

## Interview notes

- **Why not a churn/response model?** It predicts *who buys*, not *who buys because of the coupon*. In this simulation it targets sure things and ends up with zero profitable targeting share, while uplift models make ~2k EUR on the same customers.
- **How do you evaluate without knowing the individual effect?** Nobody is observed in both arms, so you evaluate on groups: rank by predicted uplift and compare treated vs control conversion within the top k (Qini curve). That only works because treatment was randomised.
- **S vs T vs X:** the S-learner can shrink the treatment effect to zero if trees never split on the flag; the T-learner doubles variance by fitting two independent models (it had the lowest rank correlation here); the X-learner reuses each arm's model to impute effects for the other arm, which helps when effects are small relative to baseline conversion.
- **Leakage-free policy choice:** the targeting share is tuned on a validation split and reported on a separate test split; ground truth is used only for the extra "true profit" column, never for training or selection.
- **Business framing:** the target metric is incremental profit (margin − coupon − contact cost), so a 'better' model is one that makes money, not one with the highest AUC.
