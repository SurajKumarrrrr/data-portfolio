from __future__ import annotations

import pytest

from onnxbench.data import generate_loans
from onnxbench.export import OnnxPredictor, to_onnx
from onnxbench.train import MODEL_NAMES, split, train_model


@pytest.fixture(scope="session")
def data():
    df = generate_loans(3000, seed=7)
    return split(df, seed=7)


@pytest.fixture(scope="session")
def trained(data):
    """Each model trained once per test session, together with its ONNX predictor."""
    train, test = data
    out = {}
    for name in MODEL_NAMES:
        model = train_model(name, train, test, seed=7)
        onnx_model = to_onnx(model.pipeline, name=name)
        out[name] = (model, onnx_model, OnnxPredictor(onnx_model))
    return out
