"""Numerical parity checks between the native scikit-learn model and its ONNX export."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from onnxbench.data import FEATURES
from onnxbench.export import OnnxPredictor, to_feeds

# float32 inference can never be bit-identical to float64 for every model; these are the
# tolerances the CI gate enforces on the positive-class probability.
DEFAULT_ATOL = 1e-4


@dataclass
class ParityReport:
    model: str
    n_rows: int
    max_abs_diff: float
    mean_abs_diff: float
    label_agreement: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def check_parity(
    name: str,
    pipeline: Pipeline,
    predictor: OnnxPredictor,
    df: pd.DataFrame,
    atol: float = DEFAULT_ATOL,
) -> ParityReport:
    """Compare probabilities and labels on ``df``; ``passed`` requires full label agreement
    and the max absolute probability difference to be within ``atol``."""
    native_proba = pipeline.predict_proba(df[FEATURES])[:, 1]
    native_label = pipeline.predict(df[FEATURES])
    onnx_label, onnx_proba = predictor.run_feeds(to_feeds(df))
    diff = np.abs(native_proba - onnx_proba[:, 1].astype(np.float64))
    agreement = float(np.mean(native_label == onnx_label))
    max_diff = float(diff.max()) if len(diff) else 0.0
    return ParityReport(
        model=name,
        n_rows=len(df),
        max_abs_diff=max_diff,
        mean_abs_diff=float(diff.mean()) if len(diff) else 0.0,
        label_agreement=agreement,
        passed=bool(max_diff <= atol and agreement == 1.0),
    )
