import pandas as pd
import pytest

from fraud_detection.data import (
    FEATURE_COLUMNS,
    MERCHANT_CATEGORIES,
    TARGET,
    GeneratorConfig,
    generate_transactions,
    time_split,
)
from fraud_detection.strategies import engineer_features

SMALL = GeneratorConfig(n_transactions=5_000, fraud_rate=0.02, n_customers=500, seed=7)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return generate_transactions(SMALL)


def test_shape_and_columns(df):
    assert len(df) == SMALL.n_transactions
    assert set(FEATURE_COLUMNS + [TARGET, "timestamp", "customer_id"]) <= set(df.columns)


def test_fraud_rate_matches_config(df):
    assert df[TARGET].sum() == round(SMALL.n_transactions * SMALL.fraud_rate)


def test_deterministic_for_same_seed(df):
    pd.testing.assert_frame_equal(df, generate_transactions(SMALL))


def test_different_seed_changes_data(df):
    other = generate_transactions(GeneratorConfig(**{**SMALL.__dict__, "seed": 8}))
    assert not df["amount"].equals(other["amount"])


def test_value_ranges(df):
    assert df["amount"].between(0.5, 20_000).all()
    assert df["hour"].between(0, 23).all()
    assert df["merchant_category"].isin(MERCHANT_CATEGORIES).all()
    assert (df["timestamp"].dt.hour == df["hour"]).all()
    assert df["timestamp"].is_monotonic_increasing


def test_fraud_is_distinguishable_but_overlapping(df):
    fraud, legit = df[df[TARGET] == 1], df[df[TARGET] == 0]
    assert fraud["is_foreign"].mean() > 2 * legit["is_foreign"].mean()
    # Mimicking frauds mean some frauds look entirely normal.
    assert (fraud["is_foreign"] == 0).mean() > 0.5


def test_time_split_is_chronological(df):
    train, val, test = time_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()


@pytest.mark.parametrize("train,val", [(0.0, 0.2), (0.8, 0.3), (0.5, 1.0)])
def test_time_split_rejects_bad_fractions(df, train, val):
    with pytest.raises(ValueError):
        time_split(df, train, val)


def test_engineered_features_have_no_nans(df):
    feats = engineer_features(df)
    assert not feats.isna().any().any()
    assert set(feats["is_night"].unique()) <= {0, 1}
