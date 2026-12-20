from __future__ import annotations

import pandas as pd
import pytest

from dvcml.features import FEATURES, TARGET, add_derived_features
from dvcml.generate import BRANDS, COLUMNS, generate_listings
from dvcml.params import Params, PrepareParams, load_params
from dvcml.prepare import clean, normalise_brand, run


def test_generator_is_deterministic():
    a = generate_listings(500, seed=1)
    b = generate_listings(500, seed=1)
    c = generate_listings(500, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_generator_schema_and_injected_mess(raw: pd.DataFrame):
    assert list(raw.columns) == COLUMNS
    assert len(raw) == 3030  # 3000 rows + 1% re-posted duplicates
    assert raw["mileage_km"].isna().any()
    assert (raw["mileage_km"] < 0).any()
    assert (raw["price_eur"] == 1).any()
    assert raw.drop(columns="listing_id").duplicated().sum() >= 30
    assert set(raw["brand"]) - set(BRANDS), "expected messy brand spellings"


def test_price_follows_depreciation(raw: pd.DataFrame):
    sane = raw[raw["price_eur"].between(500, 200_000)]
    by_age = sane.groupby(2025 - sane["year"])["price_eur"].median()
    assert by_age.loc[0] > by_age.loc[5] > by_age.loc[12]


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [("VW", "Volkswagen"), (" bmw", "BMW"), ("Mercedes Benz", "Mercedes-Benz"),
     ("Škoda", "Skoda"), ("VOLKSWAGEN ", "Volkswagen"), ("Tesla", "Tesla")],
)
def test_normalise_brand(raw_value: str, expected: str):
    assert normalise_brand(pd.Series([raw_value])).iloc[0] == expected


def test_clean_removes_bad_rows_and_reports(raw: pd.DataFrame):
    cleaned, report = clean(raw, PrepareParams())
    assert cleaned["price_eur"].between(500, 200_000).all()
    assert (cleaned["mileage_km"].dropna() >= 0).all()
    assert not cleaned.drop(columns="listing_id").duplicated().any()
    assert set(cleaned["brand"]) <= set(BRANDS)
    removed = (report["removed_duplicates"] + report["removed_price_out_of_range"]
               + report["removed_invalid_mileage"])
    assert report["rows_in"] - removed == report["rows_out"] == len(cleaned)


def test_missing_values_are_kept_for_model_imputation(raw: pd.DataFrame):
    cleaned, report = clean(raw, PrepareParams())
    assert report["missing_mileage_kept"] > 0
    assert cleaned["mileage_km"].isna().sum() == report["missing_mileage_kept"]


def test_derived_features():
    df = pd.DataFrame({"year": [2025, 2015], "mileage_km": [5_000.0, 100_000.0],
                       "had_accident": [False, True]})
    out = add_derived_features(df, reference_year=2025)
    assert out["age_years"].tolist() == [0, 10]
    assert out["km_per_year"].tolist() == [5_000.0, 10_000.0]  # age 0 divides by 1
    assert out["had_accident"].tolist() == [0, 1]


def test_split_is_disjoint_and_sized(train_test, params: Params):
    train, test = train_test
    assert set(train["listing_id"]).isdisjoint(test["listing_id"])
    share = len(test) / (len(train) + len(test))
    assert share == pytest.approx(params.prepare.test_size, abs=0.01)
    assert set(test["brand"]) == set(train["brand"])


def test_prepare_stage_writes_parquet_and_report(tmp_path, raw):
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    params_path = tmp_path / "params.yaml"
    params_path.write_text("seed: 3\n", encoding="utf-8")
    report = run(str(raw_path), str(tmp_path / "prep"), str(tmp_path / "r.json"),
                 str(params_path))
    train = pd.read_parquet(tmp_path / "prep" / "train.parquet")
    assert list(train.columns) == ["listing_id", *FEATURES, TARGET]
    assert report["train_rows"] == len(train)
    assert (tmp_path / "r.json").exists()


def test_params_validation(tmp_path):
    with pytest.raises(ValueError, match="train.model"):
        Params.from_dict({"train": {"model": "xgboost"}})
    with pytest.raises(ValueError, match="test_size"):
        Params.from_dict({"prepare": {"test_size": 1.5}})
    with pytest.raises(TypeError):
        Params.from_dict({"generate": {"n_rowz": 10}})  # typos fail loudly


def test_repo_params_yaml_is_valid():
    params = load_params("params.yaml")
    assert params.train.model_kwargs()
