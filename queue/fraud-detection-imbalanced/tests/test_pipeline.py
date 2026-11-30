import numpy as np
import pytest

from fraud_detection.data import TARGET, GeneratorConfig, generate_transactions
from fraud_detection.pipeline import run_experiment
from fraud_detection.report import write_report
from fraud_detection.strategies import STRATEGIES, build_pipeline, engineer_features

CFG = GeneratorConfig(n_transactions=6_000, fraud_rate=0.03, n_customers=600, seed=3)


@pytest.fixture(scope="module")
def train_data():
    df = generate_transactions(CFG)
    return engineer_features(df), df[TARGET].to_numpy()


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("model", ["logreg", "hgb"])
def test_every_pipeline_fits_and_beats_random(train_data, model, strategy):
    x, y = train_data
    pipe = build_pipeline(model, strategy, seed=0)
    pipe.fit(x, y)
    scores = pipe.predict_proba(x)[:, 1]
    assert scores.shape == (len(x),)
    assert np.all((scores >= 0) & (scores <= 1))
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_resampling_is_not_applied_at_predict_time(train_data):
    x, y = train_data
    pipe = build_pipeline("logreg", "smote", seed=0).fit(x, y)
    # SMOTE only changes training data; prediction returns one score per input row.
    assert len(pipe.predict_proba(x.iloc[:100])) == 100


def test_unknown_strategy_and_model():
    with pytest.raises(ValueError):
        build_pipeline("logreg", "magic")
    with pytest.raises(ValueError):
        build_pipeline("svm", "baseline").fit(*[None, None])


def test_run_experiment_and_report(tmp_path):
    result = run_experiment(CFG, models=("logreg",), strategies=("baseline", "class_weight"))
    m = result.metrics
    assert len(m) == 2
    assert m["pr_auc"].between(0, 1).all()
    assert (m["pr_auc_lo"] <= m["pr_auc"]).all() and (m["pr_auc"] <= m["pr_auc_hi"]).all()
    # class weights inflate predicted probabilities -> worse calibration (higher Brier).
    brier = m.set_index("strategy")["brier"]
    assert brier["class_weight"] > brier["baseline"]
    assert result.no_model_cost > 0
    path = write_report(result, tmp_path)
    text = path.read_text()
    assert "PR-AUC" in text and "Synthetic" in text
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "pr_curves_logreg.png").exists()
    assert (tmp_path / "cost_curve.png").exists()
