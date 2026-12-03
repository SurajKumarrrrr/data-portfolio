import pandas as pd

from pdbench.registry import Task, get_task
from pdbench.validate import compare, normalize

TASK = Task("t", "test")


def test_dtype_differences_are_ignored():
    a = pd.DataFrame({"k": ["x", "y"], "n": pd.array([1, 2], dtype="int64"), "v": [1.0, 2.0]})
    b = pd.DataFrame({"k": pd.array(["x", "y"], dtype="string"),
                      "n": pd.array([1, 2], dtype="uint32"), "v": [1.0, 2.0 + 1e-12]})
    assert compare(a, b, TASK) is None


def test_value_mismatch_is_reported():
    a = pd.DataFrame({"v": [1.0, 2.0]})
    b = pd.DataFrame({"v": [1.0, 2.5]})
    assert compare(a, b, TASK) is not None


def test_shape_and_column_mismatches():
    a = pd.DataFrame({"v": [1.0, 2.0]})
    assert "row count" in compare(a, a.head(1), TASK)
    assert "columns" in compare(a, a.rename(columns={"v": "w"}), TASK)


def test_date_columns_normalised():
    task = get_task("daily_rolling")
    a = pd.DataFrame({"day": pd.to_datetime(["2025-01-01", "2025-01-02"])})
    days = [pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-01-02").date()]
    b = pd.DataFrame({"day": days})
    assert normalize(a, task)["day"].tolist() == ["2025-01-01", "2025-01-02"]
    assert compare(a, b, task) is None
