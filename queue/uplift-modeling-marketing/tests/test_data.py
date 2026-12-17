import numpy as np
import pytest

from uplift.data import FEATURES, generate_campaign, split_frame


def test_generator_is_deterministic():
    a = generate_campaign(n=2_000, seed=7)
    b = generate_campaign(n=2_000, seed=7)
    assert a.equals(b)
    assert not a.equals(generate_campaign(n=2_000, seed=8))


def test_schema_and_ranges():
    df = generate_campaign(n=5_000, seed=1)
    for col in [*FEATURES, "treatment", "converted", "p0", "p1", "true_uplift"]:
        assert col in df.columns
    assert set(df["treatment"].unique()) == {0, 1}
    assert df[["p0", "p1"]].stack().between(0, 1).all()
    assert np.allclose(df["true_uplift"], df["p1"] - df["p0"])
    assert df["days_since_last_order"].between(0, 365).all()
    # exactly one region dummy or none (the "east" reference category)
    assert (df[["region_north", "region_south", "region_west"]].sum(axis=1) <= 1).all()


def test_all_four_segments_exist():
    df = generate_campaign(n=20_000, seed=3)
    assert (df["true_uplift"] > 0.10).mean() > 0.03  # persuadables
    assert (df["true_uplift"] < -0.02).mean() > 0.03  # sleeping dogs
    assert df["true_uplift"].mean() > 0  # coupon helps on average


def test_randomisation_is_balanced():
    df = generate_campaign(n=20_000, seed=5)
    assert abs(df["treatment"].mean() - 0.5) < 0.02
    # covariates should not differ between arms in an RCT
    diff = df.groupby("treatment")["orders_last_90d"].mean().diff().iloc[-1]
    assert abs(diff) < 0.06


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"n": 10, "treat_share": 1.0}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        generate_campaign(**kwargs)


def test_split_is_disjoint_and_complete():
    df = generate_campaign(n=3_000, seed=2)
    train, val, test = split_frame(df, seed=2)
    idx = [set(x.index) for x in (train, val, test)]
    assert not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2])
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(len(test) / len(df) - 0.3) < 0.01
    for part in (train, val, test):
        assert set(part["treatment"].unique()) == {0, 1}
