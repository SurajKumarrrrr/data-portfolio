import numpy as np
import pytest

from uplift.data import FEATURES, generate_campaign, split_frame
from uplift.metrics import qini_coefficient
from uplift.models import RandomScorer, ResponseModel, SLearner, TLearner, XLearner
from uplift.pipeline import evaluate, write_reports
from uplift.policy import (
    CampaignEconomics,
    choose_share,
    observed_incremental_profit,
    top_share_mask,
)


@pytest.fixture(scope="module")
def splits():
    df = generate_campaign(n=12_000, seed=11)
    train, _, test = split_frame(df, seed=11)
    to_xy = lambda f: (  # noqa: E731
        f[FEATURES].to_numpy(float),
        f["treatment"].to_numpy(),
        f["converted"].to_numpy(),
    )
    return to_xy(train), to_xy(test), test


@pytest.mark.parametrize("cls", [SLearner, TLearner, XLearner])
def test_meta_learners_recover_true_uplift_ranking(cls, splits):
    (X, t, y), (X_te, t_te, y_te), test = splits
    score = cls().fit(X, t, y).predict_uplift(X_te)
    assert score.shape == (len(X_te),)
    rho = np.corrcoef(np.argsort(np.argsort(score)), np.argsort(np.argsort(test["true_uplift"])))
    assert rho[0, 1] > 0.35  # T-learner is the noisiest at this sample size
    assert qini_coefficient(score, t_te, y_te) > 0.003


def test_uplift_models_beat_response_and_random(splits):
    (X, t, y), (X_te, t_te, y_te), _ = splits
    x_qini = qini_coefficient(XLearner().fit(X, t, y).predict_uplift(X_te), t_te, y_te)
    r_qini = qini_coefficient(ResponseModel().fit(X, t, y).predict_uplift(X_te), t_te, y_te)
    rand_qini = qini_coefficient(RandomScorer(0).fit(X, t, y).predict_uplift(X_te), t_te, y_te)
    assert x_qini > r_qini > rand_qini


def test_learner_rejects_single_arm():
    X = np.zeros((10, 2))
    with pytest.raises(ValueError):
        TLearner().fit(X, np.ones(10, dtype=int), np.zeros(10))


def test_economics_sure_thing_loses_money():
    econ = CampaignEconomics(margin_rate=0.3, coupon_value=5, contact_cost=0.1)
    # customer buys anyway (p0 = p1 = 0.9): coupon is pure cost
    loss = econ.expected_incremental_profit(np.array([0.9]), np.array([0.9]), np.array([50.0]))
    assert loss[0] == pytest.approx(-0.9 * 5 - 0.1)
    # persuadable: 0 -> 0.5
    gain = econ.expected_incremental_profit(np.array([0.0]), np.array([0.5]), np.array([50.0]))
    assert gain[0] == pytest.approx(0.5 * (15 - 5) - 0.1)


def test_top_share_mask():
    mask = top_share_mask(np.array([0.1, 0.9, 0.5, 0.3]), 0.5)
    assert mask.tolist() == [False, True, True, False]
    assert top_share_mask(np.arange(4.0), 0).sum() == 0
    with pytest.raises(ValueError):
        top_share_mask(np.arange(4.0), 1.5)


def test_observed_profit_and_choice():
    econ = CampaignEconomics(margin_rate=0.5, coupon_value=2, contact_cost=0)
    basket = np.full(8, 20.0)
    t = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y = np.array([1, 0, 1, 0, 1, 1, 1, 1])  # first half persuadable, second half sure things
    score = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    top = top_share_mask(score, 0.5)
    # treated earn 8 each, control 0 -> 4 * 8 = 32
    assert observed_incremental_profit(top, t, y, basket, econ) == pytest.approx(32.0)
    share, profit = choose_share(score, t, y, basket, econ, grid=np.array([0, 0.5, 1.0]))
    assert share == 0.5 and profit == pytest.approx(32.0)


def test_pipeline_end_to_end(tmp_path):
    results = evaluate(n=6_000, seed=3)
    assert set(results["models"]) == {
        "S-learner",
        "T-learner",
        "X-learner",
        "Response model",
        "Random",
    }
    assert results["baselines"]["oracle_true_uplift"]["test_profit_true_eur"] >= max(
        m["test_profit_true_eur"] for m in results["models"].values()
    )
    write_reports(results, tmp_path)
    for f in ("metrics.json", "model_comparison.md", "qini_curves.png", "deciles_x_learner.csv"):
        assert (tmp_path / f).exists()
