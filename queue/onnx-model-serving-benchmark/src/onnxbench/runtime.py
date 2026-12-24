"""Inference-side code: run an exported ONNX model with onnxruntime.

Deliberately free of scikit-learn / skl2onnx imports so the serving image only needs
onnxruntime, numpy and pandas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd

from onnxbench.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def to_feeds(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Turn a DataFrame into the ``{input_name: (n, 1) array}`` dict onnxruntime expects."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    feeds: dict[str, np.ndarray] = {}
    for c in NUMERIC_FEATURES:
        feeds[c] = df[c].to_numpy(dtype=np.float32).reshape(-1, 1)
    for c in CATEGORICAL_FEATURES:
        feeds[c] = df[c].astype(str).to_numpy(dtype=object).reshape(-1, 1)
    return feeds


class OnnxPredictor:
    """Thin wrapper around an onnxruntime session with a scikit-learn-like API."""

    def __init__(self, model: onnx.ModelProto | bytes | str | Path, intra_op_threads: int = 1):
        if isinstance(model, onnx.ModelProto):
            model = model.SerializeToString()
        elif isinstance(model, Path):
            model = str(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
        outputs = [o.name for o in self.session.get_outputs()]
        self._label_name, self._proba_name = outputs[0], outputs[1]

    @property
    def input_names(self) -> list[str]:
        return [i.name for i in self.session.get_inputs()]

    def run_feeds(self, feeds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        label, proba = self.session.run([self._label_name, self._proba_name], feeds)
        return np.asarray(label), np.asarray(proba)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.run_feeds(to_feeds(df))[1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.run_feeds(to_feeds(df))[0]
