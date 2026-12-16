"""Reference profile: everything the monitor needs from the training window, as small JSON.

Persisting a profile instead of the raw reference data means production monitoring jobs
never need access to the training set, and the profile can be versioned next to the model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driftwatch.metrics import bin_proportions, category_proportions, quantile_edges


@dataclass
class NumericProfile:
    edges: list[float]
    proportions: list[float]
    sample: list[float]  # deterministic subsample kept for KS tests
    n: int
    mean: float
    missing_rate: float


@dataclass
class CategoricalProfile:
    proportions: dict[str, float]
    n: int
    missing_rate: float

    @property
    def categories(self) -> list[str]:
        return [k for k in self.proportions if k != "__other__"]


@dataclass
class ReferenceProfile:
    numeric: dict[str, NumericProfile] = field(default_factory=dict)
    categorical: dict[str, CategoricalProfile] = field(default_factory=dict)
    prediction: NumericProfile | None = None
    baseline: dict[str, float] = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> ReferenceProfile:
        raw: dict[str, Any] = json.loads(Path(path).read_text())
        pred = raw.get("prediction")
        return cls(
            numeric={k: NumericProfile(**v) for k, v in raw["numeric"].items()},
            categorical={k: CategoricalProfile(**v) for k, v in raw["categorical"].items()},
            prediction=NumericProfile(**pred) if pred else None,
            baseline=raw.get("baseline", {}),
        )


def profile_numeric(values: np.ndarray, bins: int, sample_size: int, seed: int = 0) -> NumericProfile:
    arr = np.asarray(values, dtype=float)
    present = arr[~np.isnan(arr)]
    edges = quantile_edges(present, bins)
    rng = np.random.default_rng(seed)
    sample = present if present.size <= sample_size else rng.choice(present, sample_size, replace=False)
    return NumericProfile(
        edges=edges.tolist(),
        proportions=bin_proportions(present, edges).tolist(),
        sample=np.sort(sample).tolist(),
        n=int(arr.size),
        mean=float(present.mean()),
        missing_rate=float(1 - present.size / arr.size),
    )


def profile_categorical(values: pd.Series) -> CategoricalProfile:
    present = values.dropna().astype(str)
    cats = sorted(present.unique().tolist())
    return CategoricalProfile(
        proportions=category_proportions(present, cats),
        n=int(len(values)),
        missing_rate=float(values.isna().mean()),
    )


def build_profile(
    reference: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    scores: np.ndarray | None = None,
    baseline: dict[str, float] | None = None,
    bins: int = 10,
    sample_size: int = 2000,
) -> ReferenceProfile:
    """Fit a ReferenceProfile from the reference window (and optionally its model scores)."""
    return ReferenceProfile(
        numeric={c: profile_numeric(reference[c].to_numpy(), bins, sample_size) for c in numeric},
        categorical={c: profile_categorical(reference[c]) for c in categorical},
        prediction=profile_numeric(scores, bins, sample_size) if scores is not None else None,
        baseline=dict(baseline or {}),
    )
