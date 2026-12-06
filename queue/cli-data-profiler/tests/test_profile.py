import numpy as np
import pandas as pd
import pytest

from dataprof.inference import SemanticType
from dataprof.io import UnsupportedFileError, load_table
from dataprof.profile import numeric_details, profile_column, profile_table


def test_numeric_details_known_values():
    details, hist = numeric_details(pd.Series([1.0, 2.0, 3.0, 4.0, 100.0]), bins=5)
    assert details["min"] == 1.0
    assert details["max"] == 100.0
    assert details["median"] == 3.0
    assert details["iqr_outliers"] == 1
    assert sum(h["count"] for h in hist) == 5
    assert len(hist) == 5


def test_numeric_details_constant_column_single_bin():
    details, hist = numeric_details(pd.Series([5.0] * 10))
    assert details["std"] == 0.0
    assert len(hist) == 1


def test_profile_column_missing_and_unique():
    col = profile_column(pd.Series(["a", "b", None, "a"], name="x"))
    assert col.missing == 1
    assert col.missing_pct == 25.0
    assert col.unique == 2
    assert col.count == 3


def test_datetime_profile_detects_gap():
    dates = pd.Series(
        list(pd.date_range("2024-01-01", "2024-02-28", freq="D").astype(str))
        + list(pd.date_range("2024-04-01", "2024-05-31", freq="D").astype(str)),
        name="d",
    )
    col = profile_column(dates)
    assert col.semantic_type is SemanticType.DATETIME
    assert col.details["bucket"] == "month"
    assert col.details["empty_buckets"] == 1  # March


def test_boolean_profile_counts():
    col = profile_column(pd.Series(["yes", "no", "yes", "yes"] * 5, name="flag"))
    assert col.details["true"] == 15
    assert col.details["false"] == 5
    assert col.details["true_pct"] == 75.0


def test_profile_table_on_messy_orders(messy_csv):
    profile = profile_table(load_table(messy_csv))
    by_name = {c.name: c for c in profile.columns}
    assert profile.n_columns == 15
    assert profile.duplicate_rows > 0
    assert by_name["legacy_coupon"].semantic_type is SemanticType.EMPTY
    assert by_name["is_returned"].semantic_type is SemanticType.BOOLEAN
    assert by_name["order_date"].semantic_type is SemanticType.DATETIME
    assert by_name["unit_price_eur"].semantic_type is SemanticType.NUMERIC
    assert by_name["quantity"].details["unparseable"] > 0
    assert sum(profile.type_counts.values()) == 15


def test_parquet_and_csv_agree_on_types(tmp_path, clean_orders):
    clean_orders.to_csv(tmp_path / "o.csv", index=False)
    clean_orders.to_parquet(tmp_path / "o.parquet", index=False)
    def types(name):
        return {c.name: c.semantic_type for c in profile_table(load_table(tmp_path / name)).columns}

    csv_types, pq_types = types("o.csv"), types("o.parquet")
    assert csv_types == pq_types


def test_sampling_is_reproducible(messy_csv):
    a = load_table(messy_csv, sample_rows=500, seed=1)
    b = load_table(messy_csv, sample_rows=500, seed=1)
    assert a.sampled and len(a.df) == 500
    assert a.total_rows == 3_674  # 4,000 generated minus the injected August outage
    pd.testing.assert_frame_equal(a.df, b.df)


def test_unsupported_suffix(tmp_path):
    bad = tmp_path / "x.xlsx"
    bad.write_text("nope")
    with pytest.raises(UnsupportedFileError):
        load_table(bad)


def test_to_dict_is_json_friendly(messy_csv):
    import json

    data = profile_table(load_table(messy_csv)).to_dict()
    text = json.dumps(data)
    assert "NaN" not in text
    assert data["columns"][0]["semantic_type"] in {t.value for t in SemanticType}
    assert np.isclose(sum(c["missing"] for c in data["columns"]), data["missing_cells"])
