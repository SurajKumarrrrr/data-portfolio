import json

import numpy as np
import pytest

from onnxbench.benchmark import (
    artifact_stats,
    benchmark_model,
    repeats_for,
    speedup_table,
    summarize,
    time_call,
)
from onnxbench.pipeline import main


def test_time_call_counts_and_positive():
    calls = []
    times = time_call(lambda: calls.append(1), repeats=7, warmup=2)
    assert len(times) == 7 and len(calls) == 9
    assert (times >= 0).all()
    with pytest.raises(ValueError):
        time_call(lambda: None, repeats=0)


def test_repeats_bounds():
    assert repeats_for(1) == 500
    assert repeats_for(10_000) == 30
    assert 30 <= repeats_for(1024) <= 500


def test_summarize_math():
    r = summarize("m", "onnx", 100, np.array([1.0, 2.0, 3.0, 4.0, 100.0]))
    assert r.median_ms == 3.0
    assert r.rows_per_sec == pytest.approx(100 / 0.003)
    assert r.p95_ms > r.median_ms


def test_benchmark_model_and_speedup(trained, data):
    model, _, predictor = trained["logreg"]
    _, test = data
    results = benchmark_model("logreg", model.pipeline, predictor, test, (1, 16), 0.02)
    assert {(r.backend, r.batch_size) for r in results} == {
        (b, n) for b in ("sklearn", "onnx", "onnx+feeds") for n in (1, 16)
    }
    table = speedup_table(results)
    assert len(table) == 2
    assert (table["speedup_onnx"] > 0).all()


def test_benchmark_rejects_oversized_batch(trained, data):
    model, _, predictor = trained["logreg"]
    _, test = data
    with pytest.raises(ValueError, match="larger than"):
        benchmark_model("logreg", model.pipeline, predictor, test.head(5), (10,))


def test_artifact_stats(trained):
    model, onnx_model, _ = trained["gradient_boosting"]
    stats = artifact_stats("gradient_boosting", model.pipeline, onnx_model.SerializeToString())
    assert stats.pickle_kb > 0 and stats.onnx_kb > 0


def test_pipeline_end_to_end(tmp_path):
    out, art = tmp_path / "reports", tmp_path / "artifacts"
    code = main([
        "--rows", "1500", "--out", str(out), "--artifacts", str(art),
        "--batch-sizes", "1", "8", "--repeats-scale", "0.02",
    ])
    assert code == 0
    summary = json.loads((out / "results.json").read_text())
    assert all(p["passed"] for p in summary["parity"])
    assert {p.name for p in art.iterdir()} == {
        "logreg.onnx", "random_forest.onnx", "gradient_boosting.onnx"
    }
    assert "speed-up" in (out / "report.md").read_text()
