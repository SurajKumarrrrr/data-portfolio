# fraud-detection-imbalanced

Card-fraud detection at a 0.8 % fraud rate: SMOTE vs class weights vs undersampling, PR-AUC with bootstrap CIs, and choosing the decision threshold by expected euro cost.

[![CI](https://github.com/SurajKumarrrrr/fraud-detection-imbalanced/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/fraud-detection-imbalanced/actions/workflows/ci.yml)

> **Data note:** all transactions are **synthetic**, generated deterministically (`seed=42`) by
> `src/fraud_detection/data.py`. The numbers below show how the methods behave on this
> simulated data. They are not findings about real payment fraud.

## Problem

Fraud is rare: in this dataset fewer than 1 in 100 transactions is fraudulent. That breaks the usual defaults:

- **Accuracy is useless.** "Never fraud" scores 99.2 %.
- **ROC-AUC looks better than it is,** because the huge number of true negatives hides false alarms.
- **A 0.5 threshold is arbitrary.** Once you resample or reweight, it doesn't mean anything anymore.
- **What matters is money:** missed fraud costs the chargeback, and every alert costs analyst time and annoys customers.

This project asks a practical question: **which imbalance strategy should a fraud team actually use, and how should they pick the alert threshold?**

## Approach

```mermaid
flowchart LR
    G[Synthetic generator<br/>120k txns, 0.8% fraud] --> S[Chronological split<br/>train 70% / val 15% / test 15%]
    S --> F[Feature engineering<br/>log amount, amount vs customer avg,<br/>distance, night, device, MCC]
    F --> P{imblearn Pipeline<br/>per model x strategy}
    P -->|baseline / class_weight /<br/>SMOTE / undersample| M[LogReg & HistGradientBoosting]
    M --> V[Validation scores<br/>-> tune threshold on EUR cost and F1]
    V --> T[Test set: PR-AUC + bootstrap CI,<br/>Brier, Recall@P80, cost @0.5 vs @tuned]
```

- **Data:** customers have their own typical spend. Legitimate and fraudulent transactions come from overlapping distributions: fraud includes card-testing micro-payments, big-ticket online purchases, foreign or far-away use and new devices. **25 % of frauds deliberately look like normal behaviour** (account-takeover style), so no model can reach perfect recall.
- **Split:** chronological (train on January to March, tune on late March to mid-April, test on the second half of April). No shuffling, so there is no look-ahead leakage.
- **Strategies** (each inside an `imblearn.pipeline.Pipeline`, so resampling only ever touches training data):
  `baseline`, `class_weight="balanced"`, `SMOTE` (minority:majority = 1:2), `RandomUnderSampler` (1:10).
- **Models:** Logistic Regression (linear baseline) and HistGradientBoosting.
- **Metrics:** PR-AUC (average precision) as the headline, with a 500-sample bootstrap 95 % CI; ROC-AUC; Brier score (calibration); recall at 80 % precision.
- **Cost model:** a missed fraud costs its transaction amount. Each alert costs a €5 review, and each false alert adds €10 of customer friction. The threshold that minimises this cost is chosen **on validation** and then applied unchanged to test.

## Results

Output of `make run` (120,000 transactions, seed 42). The test window has 18,000 transactions and **145 frauds**. If no model is used, every fraud is missed and the test window costs **€19,158**.

| Model | Strategy | PR-AUC [95% CI] | ROC-AUC | Brier | Recall@P80 | F1 @0.5 | F1 @tuned | Cost @0.5 (€) | Cost @tuned (€) |
|---|---|---|---|---|---|---|---|---|---|
| hgb | class_weight | 0.592 [0.51, 0.67] | 0.897 | 0.0701 | 0.524 | 0.165 | 0.630 | 19,464 | **8,364** |
| hgb | undersample | 0.589 [0.50, 0.67] | 0.874 | 0.0097 | 0.524 | 0.507 | 0.646 | 8,640 | 9,298 |
| hgb | baseline | 0.580 [0.49, 0.66] | 0.889 | 0.0043 | 0.517 | 0.615 | 0.641 | 11,017 | 9,447 |
| hgb | smote | 0.575 [0.49, 0.65] | 0.865 | 0.0056 | 0.531 | 0.647 | 0.670 | 9,158 | 9,127 |
| logreg | baseline | 0.459 [0.38, 0.54] | 0.862 | 0.0055 | 0.359 | 0.419 | 0.495 | 16,940 | 13,958 |
| logreg | undersample | 0.444 [0.36, 0.53] | 0.872 | 0.0132 | 0.310 | 0.399 | 0.475 | 12,227 | 11,792 |
| logreg | smote | 0.419 [0.34, 0.50] | 0.875 | 0.0611 | 0.283 | 0.138 | 0.422 | 23,713 | 12,731 |
| logreg | class_weight | 0.403 [0.32, 0.48] | 0.876 | 0.1147 | 0.283 | 0.078 | 0.419 | 42,820 | 12,941 |

What the run shows (on this synthetic data):

1. **The model family matters more than the imbalance trick.** Gradient boosting beats logistic regression by about 0.13 PR-AUC, because fraud patterns are interactions (e.g. a tiny amount *and* a burst of transactions). The four HGB strategies sit within 0.017 PR-AUC of each other, and their bootstrap CIs overlap almost completely. Resampling **did not** improve ranking quality.
2. **ROC-AUC would have picked the wrong winner.** Among logistic models, `class_weight` has the highest ROC-AUC (0.876) but the lowest PR-AUC (0.403).
3. **Class weights and SMOTE break the 0.5 threshold.** HGB with class weights flags 1,119 transactions at 0.5 (precision 9 %), which costs **more than having no model** (€19,464 vs €19,158). LogReg with class weights costs €42,820. Their Brier scores are 16 to 21 times worse than the unweighted baseline: the probabilities are no longer calibrated.
4. **Cost-based threshold tuning gives the biggest gain.** Tuning on validation cut HGB/class_weight from €19,464 to **€8,364** (−56 % vs no model), and LogReg/class_weight from €42,820 to €12,941. After tuning, all HGB variants land in a narrow €8.4k to €9.4k band.
5. **Validation-tuned thresholds are noisy.** For HGB/undersample the tuned threshold did slightly *worse* on test than 0.5 (€9,298 vs €8,640). With ~140 frauds in validation, the cost curve is flat near its minimum. In production you would tune on a longer window or smooth the curve.

| Precision-recall curves (HGB, test set) | Cost vs threshold (best model) |
|---|---|
| ![PR curves](docs/pr_curves_hgb.png) | ![Cost curve](docs/cost_curve.png) |

The full threshold table (precision, recall and number of alerts at 0.5 vs the tuned threshold) is written to `reports/results.md`.

## How to run

```bash
make install        # pip install -r requirements.txt
make test           # ruff + 32 pytest tests (~7 s)
make run            # full experiment -> reports/ (~12 s on a laptop)

# custom scenario, e.g. more expensive manual reviews
PYTHONPATH=src python -m fraud_detection --review-cost 15 --fp-friction 20 --out reports
```

Python 3.11+. Runs fully offline, no downloads needed.

## Project structure

```
src/fraud_detection/
  data.py         # deterministic synthetic transactions + chronological split
  strategies.py   # feature engineering, preprocessing, imblearn pipelines per strategy
  evaluation.py   # PR-AUC, bootstrap CI, recall@precision, cost model, threshold search
  pipeline.py     # trains every (model, strategy), tunes on validation, scores on test
  report.py       # metrics.csv, results.md, PR curves, cost curve
  __main__.py     # CLI
tests/            # data, metric (hand-computed cases) and pipeline tests
docs/             # charts used in this README
```

## What I'd do next

- Run on the public [Kaggle credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (it needs a Kaggle login, so it isn't bundled) to check the conclusions on real data.
- Add behavioural features computed over windows per card (velocity, merchant novelty) with a proper point-in-time feature store, so nothing leaks.
- Calibrate scores after reweighting (isotonic / Platt on validation), so that thresholds mean something stable over time.
- Use rolling-origin backtesting across several months instead of a single test window, to get tighter estimates.
- Add cost-sensitive learning: use transaction amount as the sample weight, because missing a €2,000 fraud is worse than missing a €2 one.

## Interview notes

- **Why PR-AUC instead of ROC-AUC?** At 0.8 % prevalence, ROC-AUC is dominated by the true negatives. PR-AUC measures how clean the alert queue is. In this run, ROC-AUC ranked the worst logistic model (by PR-AUC) as the best.
- **Where does SMOTE go?** Inside the pipeline, after preprocessing, so it only sees the training data at `fit` time. If you oversample before splitting, synthetic neighbours of test frauds leak into training and inflate the scores.
- **Resampling vs threshold:** class weights and SMOTE mostly shift the scores upward. They rarely change the ranking, which you can see in the overlapping CIs. Moving the threshold gets you the same effect, and it can be chosen explicitly on business cost.
- **Why a time split?** Fraud patterns drift. Training on the past and evaluating on the future is the only setup that matches production. A random split would be optimistic.
- **Honest uncertainty:** 145 test frauds give a PR-AUC CI about ±0.08 wide. I report it so nobody "wins" by 0.01.

## License

MIT, see [LICENSE](LICENSE).
