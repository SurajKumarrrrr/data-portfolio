# recommender-system-implicit

**Product recommender for implicit feedback (views, add-to-cart, purchases): Alternating Least Squares implemented from scratch in NumPy, compared with popularity and item-kNN baselines using a leakage-free temporal offline evaluation.**

![CI](https://github.com/SurajKumarrrrr/recommender-system-implicit/actions/workflows/ci.yml/badge.svg)

> **Data note:** all interaction data is **synthetic**, generated deterministically (seed 42) with a planted low-rank taste structure and a long-tail popularity curve. The numbers below show that the pipeline and models work. They are **not** real-world benchmark results and should not be compared with numbers from published datasets.

## Problem

Most e-commerce shops never get star ratings. What they do have are click streams: a user viewed a product, put it in the cart or bought it. That is *implicit feedback*:

- there are no negatives, because "not clicked" can mean "didn't like it" or "never saw it";
- signals differ in strength (a purchase says more than a view);
- the matrix is very sparse and popularity follows a long tail.

The aim is to rank, for each user, the products they are most likely to interact with **next**, and to measure that honestly before anything reaches production.

## Approach

```mermaid
flowchart LR
    A[Event log<br/>view / cart / purchase] --> B[Aggregate<br/>weighted strength per user-item]
    B --> C[k-core filter<br/>min 5 users / items]
    C --> D[Temporal split<br/>last 3 items per user = test]
    D --> E[Inner split<br/>last 2 of train = validation]
    E --> F[ALS grid search<br/>factors x lambda x alpha]
    D --> G[Fit on full train]
    F -->|best params| G
    G --> H[Popularity / Item-kNN / ALS]
    H --> I[precision, recall, MAP, NDCG @10<br/>+ catalogue coverage]
```

1. **Signal weighting:** view = 1, add-to-cart = 3, purchase = 5, summed per (user, item).
2. **Confidence:** `c = 1 + α·log(1 + r)`, as in Hu, Koren & Volinsky (2008). The log damps users who view the same item 30 times.
3. **Temporal leave-last-3-out:** each user's 3 most recent distinct items form the test set. This is the production question ("what comes next?") and it avoids training on the future, which a random split would do.
4. **Tuning without test leakage:** hyperparameters are chosen on a validation split carved out of *train* (each user's last 2 train items). The test set is used exactly once.
5. **Models** (all share `fit` / `score` / `recommend`):
   - `PopularityRecommender`: non-personalised baseline.
   - `ItemKNNRecommender`: cosine similarity on binarised interactions, keeping the top 50 neighbours per item.
   - `ALSRecommender`: implicit ALS with exact per-user solves of `(YᵀY + Yᵀ(Cᵤ−I)Y + λI)xᵤ = YᵀCᵤpᵤ`. Precomputing `YᵀY` means each solve only touches the items that user interacted with. The full weighted loss is tracked every iteration.
6. **Metrics:** precision@10, recall@10, MAP@10, NDCG@10 (binary relevance) and catalogue coverage (the share of items that appear in at least one top-10 list).

## Results

Produced by `make run` (2,000 users, 800 items, 79,874 events → 38,812 user-item pairs after aggregation, 690 items left after the k-core filter, train density 2.4%). Test set: 6,000 held-out pairs, 3 for each of the 2,000 users.

| model | precision@10 | recall@10 | MAP@10 | NDCG@10 | coverage | fit time |
|---|---|---|---|---|---|---|
| popularity | 0.0797 | 0.2655 | 0.1273 | 0.2045 | 2.5% | <0.01 s |
| item_knn | 0.1854 | 0.6178 | 0.4070 | 0.5362 | 24.3% | 0.01 s |
| **als** | **0.2016** | **0.6720** | **0.4852** | **0.6145** | 26.4% | 0.48 s |

- **Best ALS parameters on validation:** 8 factors, λ = 50, α = 20, picked from a 27-point grid by validation NDCG@10. The generator plants an 8-dimensional taste space, so validation recovered the true rank. Larger factor counts (32) with weak regularisation overfit (validation NDCG 0.26–0.29 against 0.39 at the best setting).
- **ALS against item-kNN:** +14.6% relative NDCG@10 (0.6145 vs 0.5362) and +19% MAP@10. ALS also covers slightly more of the catalogue.
- **Personalisation matters:** popularity reaches only 0.20 NDCG and recommends just 2.5% of the catalogue.
- **Sanity check on item embeddings:** for the 50 most popular items, 97.4% of their 10 nearest ALS neighbours share the seed item's category. The chance rate is 12.5%. Category was never given to the model.
- **Convergence:** the ALS training loss falls monotonically (705,841 → 220,660 over 15 iterations). A unit test asserts this.
- The ceiling for precision@10 here is 0.30, because only 3 items per user are held out. That is why recall and NDCG are the more readable metrics in this setup.
- The absolute numbers are high because the synthetic users have very consistent tastes. On real click data, expect much lower values. The ranking of the models is the meaningful part.

## How to run

```bash
make install        # pip install -r requirements-dev.txt
make test           # pytest (19 tests, < 2 s)
make lint           # ruff
make run            # full pipeline, ~25 s on a laptop → output/results.json + results.md
make quick          # tiny data, single grid point (used as a CI smoke test)
```

Python 3.11+. The only runtime dependencies are NumPy, pandas and SciPy. No network access is needed.

## Project structure

```
src/recsys/
  data.py        # deterministic synthetic event generator (latent tastes + long tail)
  preprocess.py  # aggregation, k-core filter, temporal split, CSR + confidence
  models.py      # Popularity, Item-kNN, ALS (from scratch) behind one interface
  metrics.py     # precision / recall / AP / NDCG @k, catalogue coverage
  evaluate.py    # shared evaluation loop
  pipeline.py    # end-to-end run with validation grid search
tests/           # metrics, preprocessing (incl. no-future-leakage), model behaviour, pipeline smoke test
```

## What I'd do next

- Run on a real public implicit dataset (e.g. RetailRocket or Online Retail II) with a `scripts/download_data.py`, keeping the synthetic data for tests.
- Swap the per-user Python loop for conjugate-gradient ALS or the `implicit` library, and benchmark speed and quality against this reference version.
- Add beyond-accuracy metrics such as novelty, intra-list diversity and popularity bias, plus cold-start handling with a content-based fallback for new items.
- Serve top-k with FastAPI from precomputed factors, using an ANN index (FAISS) for item-to-item similarity.
- Batch-retrain on a schedule and compare offline NDCG with an online A/B test.

## Interview notes

- **Why ALS for implicit data?** Unobserved cells are treated as weak negatives (preference 0, confidence 1) rather than missing values. Precomputing `YᵀY` keeps each solve proportional to the user's own interactions, not to the catalogue size. I wrote it myself to show I understand the maths, and the tests check that it recovers a known block structure and that the loss decreases.
- **Why a temporal split?** A random split leaks future behaviour into training and inflates the scores. Holding out each user's most recent items matches what the model faces in production.
- **No tuning on test:** the grid search runs on an inner validation split. The chosen rank (8) matched the generator's true rank, which is a good sign the procedure works.
- **Baselines first:** popularity and item-kNN set the bar. Item-kNN is a strong, cheap, explainable baseline, and ALS has to beat it to justify being more complex.
- **Accuracy isn't everything:** I report catalogue coverage, because a model that only pushes bestsellers can score well on precision and still be bad for the shop.

## License

MIT © Suraj Kumar Ajampudi
