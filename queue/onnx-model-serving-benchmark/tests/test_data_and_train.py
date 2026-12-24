import numpy as np
import pandas as pd
import pytest

from onnxbench.data import CATEGORIES, FEATURES, NUMERIC_FEATURES, TARGET, generate_loans
from onnxbench.train import MODEL_NAMES, build_pipeline


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(generate_loans(500, seed=1), generate_loans(500, seed=1))
    assert not generate_loans(500, seed=1).equals(generate_loans(500, seed=2))


def test_generator_schema_and_ranges():
    df = generate_loans(2000, seed=3)
    assert list(df.columns) == FEATURES + [TARGET]
    assert all(df[c].dtype == np.float32 for c in NUMERIC_FEATURES)
    for col, cats in CATEGORIES.items():
        assert set(df[col]) <= set(cats)
    assert df["credit_score"].between(300, 850).all()
    assert (df.loc[df["employment_type"] == "unemployed", "months_employed"] == 0).all()
    assert 0.05 < df[TARGET].mean() < 0.5
    assert not df.isna().any().any()


def test_generator_rejects_bad_size():
    with pytest.raises(ValueError):
        generate_loans(0)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("xgboost")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_learn_signal(trained, name):
    model, _, _ = trained[name]
    assert model.test_auc > 0.65
