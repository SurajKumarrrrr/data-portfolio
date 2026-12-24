"""Convert fitted scikit-learn pipelines to ONNX (training-side code)."""

from __future__ import annotations

from pathlib import Path

import onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from sklearn.pipeline import Pipeline

from onnxbench.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from onnxbench.runtime import OnnxPredictor, to_feeds

__all__ = ["OnnxPredictor", "initial_types", "save_onnx", "to_feeds", "to_onnx"]

TARGET_OPSET = 17


def initial_types() -> list[tuple[str, object]]:
    """One named ONNX input per column: float32 for numerics, string for categoricals.

    Named per-column inputs keep the ONNX graph self-describing, which makes the
    serving layer map JSON fields to inputs without any hidden column ordering.
    """
    types: list[tuple[str, object]] = [(c, FloatTensorType([None, 1])) for c in NUMERIC_FEATURES]
    types += [(c, StringTensorType([None, 1])) for c in CATEGORICAL_FEATURES]
    return types


def to_onnx(pipeline: Pipeline, name: str = "model") -> onnx.ModelProto:
    """Convert a fitted pipeline. ZipMap is disabled so probabilities come back as a tensor."""
    clf = pipeline.steps[-1][1]
    model = convert_sklearn(
        pipeline,
        name=name,
        initial_types=initial_types(),
        options={id(clf): {"zipmap": False}},
        target_opset=TARGET_OPSET,
    )
    onnx.checker.check_model(model)
    return model


def save_onnx(model: onnx.ModelProto, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())
    return path
