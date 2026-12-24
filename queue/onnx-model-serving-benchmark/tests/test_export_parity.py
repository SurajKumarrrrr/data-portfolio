import numpy as np
import pytest

from onnxbench.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from onnxbench.export import OnnxPredictor, save_onnx, to_feeds
from onnxbench.parity import check_parity
from onnxbench.train import MODEL_NAMES


def test_to_feeds_shapes_and_dtypes(data):
    _, test = data
    feeds = to_feeds(test.head(10))
    assert set(feeds) == set(FEATURES)
    for c in NUMERIC_FEATURES:
        assert feeds[c].shape == (10, 1) and feeds[c].dtype == np.float32
    for c in CATEGORICAL_FEATURES:
        assert feeds[c].shape == (10, 1) and feeds[c].dtype == object


def test_to_feeds_missing_column(data):
    _, test = data
    with pytest.raises(KeyError, match="credit_score"):
        to_feeds(test.drop(columns="credit_score"))


def test_onnx_inputs_are_named_columns(trained):
    _, _, predictor = trained["logreg"]
    assert predictor.input_names == FEATURES


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_parity_within_tolerance(trained, data, name):
    model, _, predictor = trained[name]
    _, test = data
    report = check_parity(name, model.pipeline, predictor, test)
    assert report.passed, report
    assert report.label_agreement == 1.0
    assert report.max_abs_diff < 1e-5


def test_parity_detects_wrong_model(trained, data):
    """A gate that cannot fail is useless: pairing the wrong ONNX file must be caught."""
    _, test = data
    logreg, _, _ = trained["logreg"]
    _, _, forest_predictor = trained["random_forest"]
    report = check_parity("mismatch", logreg.pipeline, forest_predictor, test)
    assert not report.passed
    assert report.max_abs_diff > 1e-2


def test_unknown_category_is_handled(trained, data):
    """OneHotEncoder(handle_unknown='ignore') must behave the same in both runtimes."""
    model, _, predictor = trained["gradient_boosting"]
    _, test = data
    rows = test.head(20).copy()
    rows["region"] = "atlantis"
    native = model.pipeline.predict_proba(rows[FEATURES])[:, 1]
    np.testing.assert_allclose(predictor.predict_proba(rows)[:, 1], native, atol=1e-5)


def test_save_and_reload_roundtrip(tmp_path, trained, data):
    _, onnx_model, predictor = trained["logreg"]
    _, test = data
    path = save_onnx(onnx_model, tmp_path / "sub" / "logreg.onnx")
    reloaded = OnnxPredictor(path)
    np.testing.assert_array_equal(reloaded.predict(test), predictor.predict(test))
