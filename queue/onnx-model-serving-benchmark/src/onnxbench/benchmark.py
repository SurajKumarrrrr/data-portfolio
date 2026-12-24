"""Latency / throughput benchmark: native scikit-learn vs onnxruntime.

Each measurement times one ``predict_proba`` call for a batch of a given size, repeated
many times after a warm-up. We report median and p95 latency plus rows/second. Both
backends are pinned to a single thread so the comparison is about the runtime, not about
how many cores the CI machine happens to have.
"""

from __future__ import annotations

import pickle
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from onnxbench.data import FEATURES
from onnxbench.export import OnnxPredictor, to_feeds


@dataclass
class LatencyResult:
    model: str
    backend: str
    batch_size: int
    repeats: int
    median_ms: float
    p95_ms: float
    rows_per_sec: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def time_call(fn: Callable[[], object], repeats: int, warmup: int = 5) -> np.ndarray:
    """Return per-call wall times in milliseconds."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    for _ in range(warmup):
        fn()
    times = np.empty(repeats)
    for i in range(repeats):
        start = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - start) * 1000.0
    return times


def summarize(model: str, backend: str, batch_size: int, times_ms: np.ndarray) -> LatencyResult:
    median = float(np.median(times_ms))
    return LatencyResult(
        model=model,
        backend=backend,
        batch_size=batch_size,
        repeats=len(times_ms),
        median_ms=median,
        p95_ms=float(np.percentile(times_ms, 95)),
        rows_per_sec=batch_size / (median / 1000.0) if median > 0 else float("inf"),
    )


def repeats_for(batch_size: int, budget_rows: int = 200_000, lo: int = 30, hi: int = 500) -> int:
    """More repeats for small batches, fewer for large ones, bounded to [lo, hi]."""
    return int(np.clip(budget_rows // max(batch_size, 1), lo, hi))


def benchmark_model(
    name: str,
    pipeline: Pipeline,
    predictor: OnnxPredictor,
    df: pd.DataFrame,
    batch_sizes: tuple[int, ...] = (1, 32, 1024),
    repeats_scale: float = 1.0,
) -> list[LatencyResult]:
    """Benchmark three variants per batch size:

    - ``sklearn``: ``pipeline.predict_proba`` on a pandas DataFrame
    - ``onnx``: ``session.run`` on pre-built numpy feeds (pure runtime cost)
    - ``onnx+feeds``: DataFrame -> feeds conversion included (what a service pays)
    """
    results: list[LatencyResult] = []
    for bs in batch_sizes:
        if bs > len(df):
            raise ValueError(f"batch size {bs} larger than benchmark data ({len(df)} rows)")
        batch = df.iloc[:bs][FEATURES]
        feeds = to_feeds(batch)
        reps = max(5, int(repeats_for(bs) * repeats_scale))
        variants: dict[str, Callable[[], object]] = {
            "sklearn": lambda b=batch: pipeline.predict_proba(b),
            "onnx": lambda f=feeds: predictor.run_feeds(f),
            "onnx+feeds": lambda b=batch: predictor.run_feeds(to_feeds(b)),
        }
        for backend, fn in variants.items():
            results.append(summarize(name, backend, bs, time_call(fn, reps)))
    return results


@dataclass
class ArtifactStats:
    model: str
    pickle_kb: float
    onnx_kb: float
    sklearn_load_ms: float
    onnx_load_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def artifact_stats(name: str, pipeline: Pipeline, onnx_bytes: bytes) -> ArtifactStats:
    """Serialized size and cold-load time of both artifacts (median of 5 loads)."""
    pkl = pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL)
    load_pkl = time_call(lambda: pickle.loads(pkl), repeats=5, warmup=1)
    load_onnx = time_call(lambda: OnnxPredictor(onnx_bytes), repeats=5, warmup=1)
    return ArtifactStats(
        model=name,
        pickle_kb=len(pkl) / 1024,
        onnx_kb=len(onnx_bytes) / 1024,
        sklearn_load_ms=float(np.median(load_pkl)),
        onnx_load_ms=float(np.median(load_onnx)),
    )


def speedup_table(results: list[LatencyResult]) -> pd.DataFrame:
    """Pivot latency results into one row per (model, batch) with ONNX speed-ups."""
    df = pd.DataFrame([r.to_dict() for r in results])
    pivot = df.pivot_table(
        index=["model", "batch_size"], columns="backend", values="median_ms"
    ).reset_index()
    pivot["speedup_onnx"] = pivot["sklearn"] / pivot["onnx"]
    pivot["speedup_onnx_feeds"] = pivot["sklearn"] / pivot["onnx+feeds"]
    return pivot
