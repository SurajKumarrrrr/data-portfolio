"""Typed access to params.yaml.

Stages read params.yaml directly (instead of via ``dvc.api``) so every stage can also run
as a plain Python module without DVC installed, e.g. in unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODEL_CHOICES = ("ridge", "random_forest", "hist_gb")


@dataclass(frozen=True)
class GenerateParams:
    n_rows: int = 20_000
    reference_year: int = 2025


@dataclass(frozen=True)
class PrepareParams:
    test_size: float = 0.2
    min_price: float = 500
    max_price: float = 200_000
    max_mileage_km: float = 600_000


@dataclass(frozen=True)
class TrainParams:
    model: str = "hist_gb"
    log_target: bool = True
    ridge: dict[str, Any] = field(default_factory=lambda: {"alpha": 1.0})
    random_forest: dict[str, Any] = field(default_factory=dict)
    hist_gb: dict[str, Any] = field(default_factory=dict)

    def model_kwargs(self) -> dict[str, Any]:
        """Hyper-parameters of the selected model."""
        if self.model not in MODEL_CHOICES:
            raise ValueError(f"unknown model {self.model!r}; choose from {MODEL_CHOICES}")
        return dict(getattr(self, self.model))


@dataclass(frozen=True)
class EvaluateParams:
    segment_column: str = "fuel_type"


@dataclass(frozen=True)
class Params:
    seed: int = 42
    generate: GenerateParams = field(default_factory=GenerateParams)
    prepare: PrepareParams = field(default_factory=PrepareParams)
    train: TrainParams = field(default_factory=TrainParams)
    evaluate: EvaluateParams = field(default_factory=EvaluateParams)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Params:
        params = cls(
            seed=int(raw.get("seed", 42)),
            generate=GenerateParams(**raw.get("generate", {})),
            prepare=PrepareParams(**raw.get("prepare", {})),
            train=TrainParams(**raw.get("train", {})),
            evaluate=EvaluateParams(**raw.get("evaluate", {})),
        )
        params.validate()
        return params

    def validate(self) -> None:
        if self.train.model not in MODEL_CHOICES:
            raise ValueError(
                f"train.model must be one of {MODEL_CHOICES}, got {self.train.model!r}"
            )
        if not 0 < self.prepare.test_size < 1:
            raise ValueError("prepare.test_size must be in (0, 1)")
        if self.prepare.min_price >= self.prepare.max_price:
            raise ValueError("prepare.min_price must be below prepare.max_price")
        if self.generate.n_rows < 100:
            raise ValueError("generate.n_rows must be at least 100")


def load_params(path: str | Path = "params.yaml") -> Params:
    """Load and validate params.yaml."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Params.from_dict(raw)
