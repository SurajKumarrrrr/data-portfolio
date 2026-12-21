import json

import numpy as np
import pandas as pd
import pytest

from churnsurv.clv import (
    CLVConfig,
    clv_from_survival,
    conditional_survival_matrix,
    naive_clv,
    segment_clv,
)
from churnsurv.data import TRUE_LOG_HR, GeneratorConfig, generate_customers
from churnsurv.models import (
    calibration_table,
    encode_features,
    fit_best_parametric,
    fit_cox,
    hazard_ratio_table,
    holdout_concordance,
    train_test_split,
)
from churnsurv.pipeline import run


@pytest.fixture(scope="module")
def customers() -> pd.DataFrame:
    return generate_customers(GeneratorConfig(n_customers=3000, seed=3))


def test_generator_is_deterministic():
    a = generate_customers(GeneratorConfig(n_customers=200, seed=11))
    b = generate_customers(GeneratorConfig(n_customers=200, seed=11))
    pd.testing.assert_frame_equal(a, b)


def test_generator_censoring(customers):
    assert customers["churned"].isin([0, 1]).all()
    assert (customers["duration_months"] > 0).all()
    assert (customers["duration_months"] <= 30).all()
    assert 0.2 < customers["churned"].mean() < 0.8


def test_encoding_is_stable_for_single_level_subset(customers):
    x = encode_features(customers[customers["plan"] == "basic"])
    assert list(x.columns) == list(TRUE_LOG_HR)
    assert x["plan_premium"].sum() == 0


def test_cox_recovers_true_hazard_ratios(customers):
    train, test = train_test_split(customers, seed=0)
    cph = fit_cox(train)
    hr = hazard_ratio_table(cph)
    assert hr["true_in_ci"].sum() >= len(hr) - 1  # 95% CIs: allow one miss
    assert hr.loc["contract_annual", "hr"] < 0.6  # strongest protective effect
    assert 0.55 < holdout_concordance(cph, test) < 0.8


def test_calibration_table(customers):
    train, test = train_test_split(customers, seed=0)
    calib = calibration_table(fit_cox(train), test, horizon=12.0)
    assert calib["n"].sum() == len(test)
    assert calib["abs_error"].mean() < 0.06


def test_parametric_selection_prefers_weibull(customers):
    choice = fit_best_parametric(customers)
    assert choice.name == "weibull"  # the generator is Weibull PH
    assert set(choice.aic) == {"weibull", "lognormal", "loglogistic"}


def test_clv_formula_hand_computed():
    cfg = CLVConfig(horizon_months=2, annual_discount_rate=0.0, gross_margin=0.5)
    clv = clv_from_survival(np.array([[1.0, 0.5]]), np.array([10.0]), cfg)
    assert clv[0] == pytest.approx(0.5 * 10 * (1.0 + 0.5))


def test_clv_rejects_wrong_shape():
    with pytest.raises(ValueError):
        clv_from_survival(np.ones((1, 3)), np.array([10.0]), CLVConfig(horizon_months=2))


def test_naive_clv_full_retention_is_discounted_annuity():
    cfg = CLVConfig(horizon_months=12, annual_discount_rate=0.10, gross_margin=1.0)
    clv = naive_clv(np.array([100.0]), 0.0, cfg)[0]
    assert 1200 / 1.10 < clv < 1200


def test_conditional_survival_increases_with_tenure(customers):
    choice = fit_best_parametric(customers)
    one = pd.concat([customers.head(1)] * 2, ignore_index=True)
    cs = conditional_survival_matrix(choice.model, one, np.array([0.0, 24.0]), 12)
    assert np.all(np.diff(cs, axis=1) <= 1e-12)  # survival is non-increasing
    # decreasing Weibull hazard: a customer who already stayed 2 years is safer
    assert cs[1, -1] > cs[0, -1]


def test_segment_clv_sorted():
    df = pd.DataFrame({"plan": ["a", "a", "b"]})
    seg = segment_clv(df, np.array([1.0, 3.0, 5.0]), ["plan"])
    assert seg["plan"].tolist() == ["b", "a"]
    assert seg["mean_clv_eur"].tolist() == [5.0, 2.0]


def test_pipeline_end_to_end(tmp_path):
    m = run(1500, 5, tmp_path / "reports", tmp_path / "data")
    assert (tmp_path / "data" / "customers.csv").exists()
    for f in ["metrics.json", "summary.md", "km_contract.png", "segment_clv.csv"]:
        assert (tmp_path / "reports" / f).exists()
    saved = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert saved == json.loads(json.dumps(m))
    assert m["by_contract"]["logrank_p"] < 0.01
    assert m["clv"]["active_total_clv_eur"] > 0
