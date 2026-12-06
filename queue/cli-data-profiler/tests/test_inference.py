import numpy as np
import pandas as pd
import pytest

from dataprof.inference import SemanticType, infer_type, to_boolean, to_numeric


def s(values, name="col"):
    return pd.Series(values, name=name, dtype=object)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["1.5", "2.0", "3.25"] * 10, SemanticType.NUMERIC),
        (["yes", "no", "yes"] * 10, SemanticType.BOOLEAN),
        (["0", "1", "1"] * 10, SemanticType.BOOLEAN),
        (["Ja", "Nein"] * 10, SemanticType.BOOLEAN),
        (["2024-01-01", "2024-02-15", "2024-03-31"] * 10, SemanticType.DATETIME),
        (["red", "green", "blue"] * 10, SemanticType.CATEGORICAL),
        ([None, None, np.nan], SemanticType.EMPTY),
    ],
)
def test_infer_basic_types(values, expected):
    assert infer_type(s(values)) is expected


def test_integers_are_not_misread_as_dates():
    assert infer_type(s([str(v) for v in range(1000, 1100)])) is SemanticType.NUMERIC


def test_unique_integer_named_id_is_identifier():
    assert infer_type(s([str(v) for v in range(50)], name="order_id")) is SemanticType.IDENTIFIER


def test_unique_strings_without_spaces_are_identifier():
    values = [f"SKU-{i:05d}" for i in range(100)]
    assert infer_type(s(values, name="sku")) is SemanticType.IDENTIFIER


def test_free_text_is_text():
    values = [f"this is a fairly long free text comment number {i}" for i in range(100)]
    assert infer_type(s(values)) is SemanticType.TEXT


def test_numeric_tolerates_a_few_bad_values():
    values = [str(i) for i in range(1, 100)] + ["n/a"]
    assert infer_type(s(values)) is SemanticType.NUMERIC


def test_german_decimal_comma_is_parsed():
    parsed = to_numeric(s(["1,5", "2,25", "3,0"]))
    assert parsed.tolist() == [1.5, 2.25, 3.0]
    assert infer_type(s(["1,5", "2,25", "3,0", "4,75"] * 5)) is SemanticType.NUMERIC


def test_native_dtypes():
    assert infer_type(pd.Series([True, False] * 5)) is SemanticType.BOOLEAN
    assert infer_type(pd.Series(pd.date_range("2024", periods=5))) is SemanticType.DATETIME
    assert infer_type(pd.Series(np.linspace(0, 1, 30))) is SemanticType.NUMERIC


def test_to_boolean_keeps_missing():
    out = to_boolean(s(["yes", None, "no"]))
    assert out.iloc[0] is np.True_ or bool(out.iloc[0]) is True
    assert pd.isna(out.iloc[1])
    assert bool(out.iloc[2]) is False
