# dvc-reproducible-ml-pipeline

A used-car price model built as a **4-stage DVC pipeline** (generate → prepare → train → evaluate). Every number comes from `params.yaml`, every stage is cached, and model choices are compared with `dvc exp` and `dvc metrics diff`.

[![CI](https://github.com/SurajKumarrrrr/dvc-reproducible-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/dvc-reproducible-ml-pipeline/actions/workflows/ci.yml)

> **The data is synthetic.** A seeded generator (`src/dvcml/generate.py`) produces 20,000 used-car listings from a hand-written pricing formula: brand base price, exponential depreciation, mileage, power, fuel type, accidents and a city premium, plus noise. It also injects real-world mess on purpose. The model results below show that the *pipeline* works. They are **not** findings about the German used-car market.

## Problem

A notebook that "got R² 0.96 last Tuesday" is hard to trust. Which data version did it use? Which hyper-parameters? Was the test set touched during preprocessing? Can a colleague get the same number?
This project makes those questions answerable:

- **Reproducible:** `git clone && make install && dvc repro` rebuilds the data, the model and the metrics bit-for-bit (fixed seeds; `dvc.lock` pins the hash of every input and output).
- **Incremental:** change one hyper-parameter and only `train` + `evaluate` re-run. Data stages come from the cache.
- **Comparable:** experiments are tracked as git refs, and metrics and params can be diffed between commits or experiments.

## Approach

```mermaid
flowchart LR
    P[(params.yaml)] -.-> G & PR & T & E
    G["generate<br/>synthetic listings<br/>+ injected mess"] -->|data/raw/listings.csv| PR["prepare<br/>clean · features · split"]
    PR -->|data/prepared/train.parquet| T["train<br/>sklearn Pipeline<br/>ridge / RF / HistGB"]
    PR -->|data/prepared/test.parquet| E
    T -->|models/model.joblib| E["evaluate<br/>vs. baseline · segments<br/>permutation importance"]
    PR -.-> R1[/reports/prepare.json/]
    E -.-> R2[/reports/metrics.json<br/>reports/plots/*.csv/]
```

| Stage | What it does | DVC tracks |
|---|---|---|
| `generate` | 20k listings plus deliberate quirks: brand spellings (`VW`, ` bmw`, `Škoda`), 3% missing mileage, 2% missing power, "1 €" placeholder ads, extra-zero prices, negative mileage, 1% re-posted duplicates | `seed`, `generate.*`, code |
| `prepare` | Canonicalises brands, drops duplicates and out-of-range rows, adds `age_years` and `km_per_year`, makes a stratified 80/20 split. Missing values are **kept** | `prepare.*`, `generate.reference_year`, code, raw data |
| `train` | `ColumnTransformer` (imputation, encoding, scaling) + estimator inside one sklearn `Pipeline`, optionally wrapped in `TransformedTargetRegressor` (log target) | `train.*`, `features.py`, train set |
| `evaluate` | MAE / RMSE / MAPE / R² against a rule-of-thumb baseline (median price per brand × age bucket), MAE per fuel type, permutation importance | `evaluate.*`, `train.model`, model, both splits |

Design choices:

- **Stages read `params.yaml` themselves** (typed dataclasses, unknown keys fail loudly) rather than through `dvc.api`. So every stage is also a plain `python -m` module and is unit-testable without DVC.
- **No leakage:** everything *learned* from data (imputation medians, encoder vocabularies, scaling) sits inside the sklearn pipeline and is fit on the train split only. `prepare` does row-level cleaning only.
- **Fine-grained params:** `evaluate` depends on `train.model`, not all of `train`, and `prepare` depends on `generate.reference_year`, not all of `generate`. Changing `n_rows` re-runs everything; changing a tree depth doesn't touch the data.
- **`run_all.py`** executes the exact `cmd` strings from `dvc.yaml` in topological order. It is the no-DVC fallback, with no second copy of the pipeline that could drift out of sync.

## Results

All numbers below are real output from `dvc repro` and `scripts/run_experiments.sh` (seed 42, Python 3.13, scikit-learn 1.9, DVC 3.67) on the synthetic data.

**Data cleaning** (`reports/prepare.json`): 20,200 raw rows → 200 duplicates, 99 out-of-range prices and 42 invalid mileages removed → 19,859 rows (15,887 train / 3,972 test). 596 missing mileages and 389 missing power values were kept for in-model imputation.

**Experiments** (`dvc exp show`, test set, prices in EUR):

| Experiment | Model | Log target | MAE | RMSE | MAPE | R² |
|---|---|---|---:|---:|---:|---:|
| baseline: median per brand × age bucket | n/a | n/a | 3,347 | 5,134 | 23.4% | 0.858 |
| `hist_gb` (default in `params.yaml`) | HistGradientBoosting | yes | **1,687** | **2,738** | 10.3% | **0.960** |
| `ridge` | Ridge | yes | 1,710 | 2,802 | 10.3% | 0.958 |
| `random_forest` | RandomForest | yes | 2,207 | 3,518 | 13.9% | 0.933 |
| `hist_gb-raw-target` | HistGradientBoosting | no | 1,752 | 2,811 | 11.9% | 0.957 |
| `ridge-raw-target` | Ridge | no | 4,207 | 5,589 | 49.5% | 0.832 |

- The default model cuts MAE by **49.6%** against the baseline. MAE by fuel type: Diesel 1,539 · Petrol 1,540 · Hybrid 1,820 · Electric 2,643 € (EVs are the pricier, smaller segment).
- **The log target is what makes a linear model work.** Ridge goes from *worse than the baseline* (MAE 4,207) to almost the best model (1,710). Prices depend *multiplicatively* on age and mileage, so they are linear in log space. A unit test (`test_log_target_is_what_makes_a_linear_model_work`) pins this behaviour down.
- Honest caveat: Ridge comes this close only because the synthetic generator is nearly log-linear by construction. On real listings I would expect a bigger gap in favour of the boosted trees.
- Permutation importance (MAE increase when a feature is shuffled): `age_years` 9,069 € ≫ `brand` 2,008 € > `power_kw` 1,736 € > `mileage_km` 617 € > `body_type` 520 €. The rest are below 350 €.

**Caching** (same machine): a cold `dvc repro` took **6.5 s**. A second `dvc repro` took **0.6 s** (`Data and pipelines are up to date`). Five experiments took 28 s in total, and each skipped `generate` and `prepare`. Re-running the `hist_gb` experiment was served from DVC's run cache (`Stage 'train' is cached - skipping run`).

**Metrics diff** after switching off the log target (`dvc metrics diff --md`, HEAD vs. workspace):

| Metric | HEAD | workspace | Change |
|---|---:|---:|---:|
| model.mae | 1686.87 | 1752.08 | +65.21 |
| model.rmse | 2737.73 | 2810.85 | +73.12 |
| model.r2 | 0.9596 | 0.9574 | −0.0022 |

## How to run

```bash
make install        # pip install -r requirements.txt (includes dvc)
make run            # dvc repro + dvc metrics show
make experiments    # 5 dvc experiments + comparison table (needs a git repo)
make test           # pytest: unit tests + a real `dvc repro` caching test in a temp dir
make lint           # ruff
make run-nodvc      # same stages without DVC (no caching)
```

To try your own change:

```bash
dvc exp run -S train.hist_gb.learning_rate=0.1 -S train.hist_gb.max_iter=600
dvc exp show --md
dvc params diff && dvc metrics diff
dvc dag            # prints the stage graph
```

In a team setup you would add a remote (`dvc remote add -d storage s3://…`) so that `dvc push` / `dvc pull` share the cached data and models instead of everyone recomputing them.

## Project structure

```
├── dvc.yaml                  # pipeline definition: cmd, deps, params, outs, metrics, plots
├── dvc.lock                  # hashes of every dep/out from the last repro (committed)
├── params.yaml               # all tunables: seed, sizes, thresholds, model + hyper-parameters
├── reports/                  # metrics.json + prepare.json (committed, small; plots are git-ignored)
├── src/dvcml/
│   ├── params.py             # typed, validated params.yaml loader
│   ├── generate.py           # stage 1: synthetic messy listings
│   ├── prepare.py            # stage 2: cleaning, features, stratified split
│   ├── features.py           # feature lists + derived features (shared)
│   ├── train.py              # stage 3: sklearn Pipeline per model family
│   ├── evaluate.py           # stage 4: metrics, baseline, segments, importance
│   └── run_all.py            # run dvc.yaml stages in topological order without DVC
├── scripts/run_experiments.sh
├── tests/                    # 35 tests: data, cleaning, models, metrics, dvc.yaml consistency, dvc repro
└── .github/workflows/ci.yml  # ruff + pytest + dvc repro + "second repro must be a no-op"
```

## What I'd do next

- Add an S3/MinIO DVC remote and a CI job that runs `dvc pull` and `dvc exp run`, then posts `dvc metrics diff` as a PR comment (CML-style).
- Hyper-parameter search with `dvc exp run --queue` over a grid and `dvc queue start -j 4`.
- Model gate: fail CI if `model.mae` regresses by more than X% against `main`.
- Replace the generator with a real dataset behind a `download` stage that pins the file hash, plus a data-validation stage (pandera) before `prepare`.
- Log-scale residual plots and calibrated prediction intervals (quantile HistGB).

## Interview notes

- **Why DVC rather than a Makefile?** Make compares timestamps. DVC compares content hashes of code, data *and* the specific params keys a stage declares, and records them in `dvc.lock`. That gives correct invalidation (touching a file without changing it re-runs nothing), a shareable cache, and experiments stored as git refs.
- **Leakage-safe preprocessing:** cleaning that doesn't learn from data happens before the split. Imputation, encoding and scaling live inside the sklearn `Pipeline`, so they are fit on train only and shipped *with* the model. The same artefact handles unseen brands and missing mileage at inference (tested).
- **Baseline first:** a dealer-style "median per brand × age" rule gives the model something concrete to beat (MAE 3,347 € → 1,687 €). It also exposed that Ridge on raw euros is *worse than the rule of thumb*, and the log target fixes that.
- **Testing a pipeline, not just functions:** besides unit tests, the tests check that `dvc.yaml` is consistent (declared params exist, every CLI output path is declared, every stage depends on its own code) and run a real `dvc repro` three times: cold, no-op, and after changing `train.model`, where only `train` and `evaluate` may run.
- **Honesty about synthetic data:** I can explain exactly why Ridge looks so good here (a near log-linear generator) and why I'd expect that to change on real listings.
