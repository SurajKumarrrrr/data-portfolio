import numpy as np
import pytest
import scipy.sparse as sp

from recsys.data import SyntheticConfig, generate_interactions
from recsys.evaluate import fit_and_evaluate
from recsys.models import ALSRecommender, ItemKNNRecommender, PopularityRecommender
from recsys.pipeline import run
from recsys.preprocess import (
    aggregate_events,
    build_matrix,
    confidence,
    ground_truth,
    temporal_leave_last_out,
)


@pytest.fixture(scope="module")
def two_blocks() -> sp.csr_matrix:
    """Users 0-9 like items 0-4, users 10-19 like items 5-9 (each user misses one item)."""
    rows, cols = [], []
    for u in range(20):
        block = range(0, 5) if u < 10 else range(5, 10)
        for i in block:
            if i % 5 != u % 5:
                rows.append(u)
                cols.append(i)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(20, 10))


@pytest.fixture(scope="module")
def small_split():
    events, _ = generate_interactions(SyntheticConfig(n_users=300, n_items=120, seed=3))
    train_df, test_df = temporal_leave_last_out(aggregate_events(events), n_test=3)
    train = build_matrix(train_df, 300, 120)
    return train, ground_truth(test_df)


def test_recommend_excludes_seen_and_is_sorted(two_blocks):
    model = PopularityRecommender().fit(two_blocks)
    recs = model.recommend(0, two_blocks, k=5)
    seen = set(two_blocks[0].indices)
    assert not seen & set(recs.tolist())
    scores = model.score(0, two_blocks)[recs]
    assert np.all(np.diff(scores) <= 0)


@pytest.mark.parametrize(
    "model",
    [
        ItemKNNRecommender(n_neighbors=5),
        ALSRecommender(factors=4, regularization=0.1, iterations=10),
    ],
)
def test_personalised_models_recover_block_structure(two_blocks, model):
    fit_m = confidence(two_blocks, alpha=10) if isinstance(model, ALSRecommender) else two_blocks
    model.fit(fit_m)
    # The one missing in-block item must be the top recommendation.
    assert model.recommend(0, two_blocks, k=1)[0] == 0
    assert model.recommend(12, two_blocks, k=1)[0] == 7


def test_als_loss_decreases(two_blocks):
    model = ALSRecommender(factors=4, regularization=0.1, iterations=8).fit(
        confidence(two_blocks, alpha=10)
    )
    hist = model.loss_history_
    assert len(hist) == 8
    assert all(b <= a + 1e-6 for a, b in zip(hist, hist[1:], strict=False))


def test_als_similar_items_stay_in_block(two_blocks):
    model = ALSRecommender(factors=4, iterations=10).fit(confidence(two_blocks, alpha=10))
    assert set(model.similar_items(0, k=4).tolist()) == {1, 2, 3, 4}


def test_personalised_models_beat_popularity(small_split):
    train, truth = small_split
    pop = fit_and_evaluate(PopularityRecommender(), train, train, truth, k=10)
    als = fit_and_evaluate(
        ALSRecommender(factors=16, regularization=1.0, iterations=8),
        confidence(train, alpha=20),
        train,
        truth,
        k=10,
    )
    assert als.ndcg > pop.ndcg
    assert als.coverage > pop.coverage
    assert 0 <= als.precision <= 1 and 0 <= als.recall <= 1


def test_pipeline_quick_run(tmp_path):
    report = run(tmp_path, k=10, quick=True)
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "results.md").read_text().startswith("| model |")
    models = {r["model"] for r in report["test_results"]}
    assert models == {"popularity", "item_knn", "als"}
