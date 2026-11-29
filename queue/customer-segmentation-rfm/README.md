# customer-segmentation-rfm

RFM scoring + KMeans clustering that turns a raw transaction log into named, business-ready customer segments with a recommended CRM action for each.

![CI](https://github.com/SurajKumarrrrr/customer-segmentation-rfm/actions/workflows/ci.yml/badge.svg)

> **Data note:** all data is **synthetic**, generated deterministically (fixed seed) to look like an
> "Online Retail"-style e-commerce log. The numbers below describe this simulated shop and are not
> real-world findings. Because each simulated customer has a hidden behavioural persona, the
> segmentation can be checked against a known ground truth, which is impossible with real data.

## Problem

A CRM or marketing team cannot run 4,000 individual campaigns. They need a small number of groups
that are (1) clearly different in behaviour, (2) stable, and (3) map to an action: "reward",
"win back", "onboard", "stop spending money on". RFM (Recency, Frequency, Monetary) is the standard
language for this. The question is whether a data-driven clustering adds something over the classic
rule-based RFM grid.

## Approach

```mermaid
flowchart LR
    A[Synthetic invoice lines<br/>77,762 rows] --> B[Clean<br/>drop cancellations,<br/>anonymous, zero-price]
    B --> C[RFM per customer<br/>recency days, invoices, EUR]
    C --> D[Quintile scores 1-5<br/>+ rule-based R x F grid]
    C --> E[log1p + StandardScaler]
    E --> F[KMeans, k = 2..8<br/>silhouette, Davies-Bouldin]
    F --> G[Name clusters<br/>Hungarian match to prototypes]
    D --> G
    G --> H[Segment profiles<br/>+ CRM actions]
    H --> I[CSV, metrics.json,<br/>charts, report.md]
```

- **Cleaning** (`rfm.py`): removes lines without a customer id, cancellations (`C` invoices or
  negative quantity) and zero-price lines before anything is aggregated.
- **RFM + scoring**: quintile scores use `rank(method="first")` before `qcut`, because frequency is
  full of ties (most customers buy once) and plain `qcut` would fail or produce uneven bins.
- **Rule-based baseline**: the classic 10-segment R x F grid (Champions, At Risk, Hibernating, ...).
- **Clustering** (`clustering.py`): RFM values are log-transformed (all three are heavily
  right-skewed) and standardised, then KMeans is fitted for k = 2..8.
- **Choosing k**: silhouette is highest at k = 2, which only separates "active" from "inactive".
  That split is useless for targeting, so k is chosen as the best silhouette among k >= 4.
- **Naming**: each cluster's mean (R score, F/M score) is matched one-to-one to named prototypes
  with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`), so names are unique and do
  not depend on the arbitrary KMeans label order.
- **Validation**: seed stability (mean pairwise ARI over 5 KMeans initialisations) and agreement with
  the hidden personas (ARI) for both KMeans and the rule grid.

## Results

Produced by `make run` (4,000 customers, seed 42):

| Metric | Value |
|---|---|
| Raw invoice lines / removed in cleaning | 77,762 / 2,264 |
| Customers / total revenue | 4,000 / 2,238,995 EUR |
| Silhouette by k (2 → 8) | 0.486, 0.416, 0.430, 0.410, **0.458**, 0.419, 0.427 |
| Chosen k (best silhouette with k >= 4) | **6** (Davies-Bouldin 0.749, the lowest of all k) |
| Seed stability (mean pairwise ARI) | 0.996 |
| ARI vs hidden persona: **KMeans** | **0.712** |
| ARI vs hidden persona: rule-based RFM grid | 0.524 |
| ARI with k = 2 (for comparison) | 0.300 |

Segment profiles:

| Segment | Customers | % customers | % revenue | Median recency (days) | Median orders | Median spend (EUR) | Avg order value (EUR) |
|---|---|---|---|---|---|---|---|
| Champions | 430 | 10.8 | 46.0 | 10 | 22 | 2,130 | 110.8 |
| At-Risk High Value | 483 | 12.1 | 22.4 | 257 | 10 | 921 | 102.8 |
| Loyal Regulars | 711 | 17.8 | 20.7 | 32 | 9 | 616 | 73.7 |
| Drifting Occasionals | 808 | 20.2 | 6.5 | 143.5 | 3 | 164 | 55.3 |
| Lost | 1,037 | 25.9 | 2.5 | 469 | 1 | 48 | 43.6 |
| New & Promising | 531 | 13.3 | 1.9 | 22 | 1 | 70 | 57.3 |

What this says about the simulated shop:

- **Concentration:** 10.8 % of customers (Champions) generate 46.0 % of revenue; the top three
  segments (40.7 % of customers) generate 89.1 %.
- **Biggest lever:** the At-Risk High Value group (483 customers, 22.4 % of lifetime revenue) has
  a median of 257 days since the last order. This is where a win-back campaign pays off most.
- **Where not to spend:** Lost customers are a quarter of the base but 2.5 % of revenue.
- **KMeans vs rules:** clustering recovered the hidden personas better than the fixed R x F grid
  (ARI 0.712 vs 0.524). The crosstab in `reports/report.md` shows the remaining confusion is
  mostly occasional buyers being split between "Drifting Occasionals" and "Lost", which is
  a fuzzy boundary by construction.

![Customer share vs revenue share](docs/segment_share.png)
![Snake plot](docs/snake_plot.png)

## How to run

```bash
make install      # pip install -r requirements.txt
make test         # ruff + pytest (23 tests)
make run          # writes reports/: CSVs, metrics.json, 3 charts, report.md
```

Options: `PYTHONPATH=src python -m rfm_segmentation --customers 10000 --seed 7 --k 5 --out reports`.

Outputs in `reports/`: `customer_segments.csv` (one row per customer with R/F/M, scores, rule
segment and cluster segment), `segment_profiles.csv` (incl. recommended action), `k_selection.csv`,
`metrics.json`, `report.md` and PNG charts.

## Project structure

```
src/rfm_segmentation/
  data.py         # deterministic synthetic transactions + hidden personas
  rfm.py          # cleaning, RFM, quintile scores, rule-based R x F segments
  clustering.py   # features, k selection, stability, Hungarian cluster naming
  profiles.py     # segment profile table + CRM actions
  pipeline.py     # end-to-end run and output writing
  report.py       # matplotlib charts + Markdown report
  __main__.py     # CLI
tests/            # unit tests + end-to-end pipeline test
docs/             # charts used in this README
```

## What I'd do next

- Run it on the public UCI "Online Retail II" dataset (same column layout) and compare segments.
- Track segment migration month over month (e.g. how many Loyal Regulars became At-Risk).
- Add a predictive layer: churn probability or customer lifetime value (BG/NBD + Gamma-Gamma)
  per customer, so actions are ranked by expected value, not only by segment.
- Try Gaussian Mixture Models for soft membership on the fuzzy Occasional/Lost boundary.

## Interview notes

- **Why log-transform before KMeans?** RFM is heavily right-skewed; without it, a few big spenders
  dominate Euclidean distance and KMeans mostly splits on monetary value.
- **Why not just take the best silhouette?** It picked k = 2 ("active vs inactive", ARI 0.30).
  I added a business constraint (k >= 4) and then let the metric choose within it; k = 6 also had
  the lowest Davies-Bouldin score, so two metrics agree.
- **How do you validate unsupervised results?** Seed stability (ARI 0.996), a rule-based baseline,
  and, because the data is synthetic, agreement with hidden ground truth. On real data I would
  replace the last one with campaign uplift per segment.
- **Why Hungarian matching for names?** KMeans labels are arbitrary and change between runs.
  Matching cluster centroids to prototypes gives stable, unique, explainable names, which matters
  when a CRM tool consumes the output.
- **Tie handling in quintiles:** `rank(method="first")` before `qcut` keeps bins equal-sized even
  when 29 % of customers have exactly one order.

## License

MIT, see [LICENSE](LICENSE).
