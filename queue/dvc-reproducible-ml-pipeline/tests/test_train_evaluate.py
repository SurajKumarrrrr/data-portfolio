from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dvcml.evaluate import baseline_predict, evaluate, regression_metrics, segment_mae
from dvcml.features import FEATURES, TARGET
from dvcml.params import TrainParams
from dvcml.train import build_model, train

SMALL = {
    "ridge": {"alpha": 1.0},
    "random_forest": {"n_estimators": 30, "max_depth": 10},
    "hist_gb": {"max_iter": 100},
}


def test_regression_metrics_known_values():
    m = regression_metrics(np.array([100.0, 200.0, 300.0]), np.array([110.0, 190.0, 330.0]))
    assert m["mae"] == pytest.approx(50 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert m["mape_pct"] == pytest.approx((10 + 5 + 10) / 3)
    assert m["r2"] == pytest.approx(1 - 1100 / 20000)


def test_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_metrics(y, y) == {"mae": 0.0, "rmse": 0.0, "mape_pct": 0.0, "r2": 1.0}


def test_baseline_uses_group_median_and_falls_back():
    train = pd.DataFrame({"brand": ["A", "A", "B"], "age_years": [1, 1, 10],
                          TARGET: [10_000.0, 12_000.0, 3_000.0]})
    test = pd.DataFrame({"brand": ["A", "C"], "age_years": [0, 1]})
    pred = baseline_predict(train, test)
    assert pred[0] == 11_000.0  # median of brand A, age 0-2
    assert pred[1] == 10_000.0  # unseen brand -> global median


def test_segment_mae():
    test = pd.DataFrame({"fuel_type": ["Diesel", "Diesel", "Petrol"], TARGET: [10.0, 20.0, 30.0]})
    assert segment_mae(test, np.array([12.0, 16.0, 30.0]), "fuel_type") == {
        "Diesel": 3.0, "Petrol": 0.0}


@pytest.mark.parametrize(
    ("model_name", "log_target"),
    [("ridge", True), ("random_forest", True), ("random_forest", False),
     ("hist_gb", True), ("hist_gb", False)],
)
def test_models_beat_baseline(train_test, model_name, log_target):
    tr, te = train_test
    params = TrainParams(model=model_name, log_target=log_target, **SMALL)
    model = train(tr, params, seed=0)
    pred = model.predict(te[FEATURES])
    assert pred.shape == (len(te),)
    model_mae = regression_metrics(te[TARGET], pred)["mae"]
    base_mae = regression_metrics(te[TARGET], baseline_predict(tr, te))["mae"]
    assert model_mae < base_mae


def test_log_target_is_what_makes_a_linear_model_work(train_test):
    """Prices depend multiplicatively on age/mileage: linear in log space, not in euros."""
    tr, te = train_test
    maes = {}
    for log_target in (True, False):
        model = train(tr, TrainParams(model="ridge", log_target=log_target), seed=0)
        maes[log_target] = regression_metrics(te[TARGET], model.predict(te[FEATURES]))["mae"]
    base_mae = regression_metrics(te[TARGET], baseline_predict(tr, te))["mae"]
    assert maes[True] < base_mae < maes[False]


def test_training_is_reproducible(train_test):
    tr, te = train_test
    params = TrainParams(model="random_forest", **SMALL)
    p1 = train(tr, params, seed=1).predict(te[FEATURES])
    p2 = train(tr, params, seed=1).predict(te[FEATURES])
    np.testing.assert_allclose(p1, p2, rtol=1e-9)  # parallel float sums


def test_model_handles_unseen_category_and_missing_values(train_test):
    tr, te = train_test
    for name in SMALL:
        model = train(tr, TrainParams(model=name, **SMALL), seed=0)
        row = te[FEATURES].head(1).copy()
        row["brand"] = "Lada"
        row["mileage_km"] = np.nan
        assert np.isfinite(model.predict(row)).all()


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model(TrainParams(model="svm"), seed=0)


def test_evaluate_outputs(train_test):
    tr, te = train_test
    model = train(tr, TrainParams(model="hist_gb", **SMALL), seed=0)
    metrics, preds, importance = evaluate(model, tr, te, "fuel_type", seed=0)
    assert metrics["model"]["r2"] > 0.85
    assert metrics["mae_improvement_vs_baseline_pct"] > 0
    assert set(metrics["mae_by_fuel_type"]) == set(te["fuel_type"])
    assert len(preds) == len(te)
    assert set(importance["feature"]) == set(FEATURES)
    assert importance.iloc[0]["feature"] == "age_years"
