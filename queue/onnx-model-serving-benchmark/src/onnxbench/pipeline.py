"""End-to-end run: generate data -> train -> export to ONNX -> parity gate -> benchmark -> report.

Usage: ``python -m onnxbench.pipeline --rows 20000 --seed 42``
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import onnxruntime as ort
import pandas as pd
import sklearn

from onnxbench.benchmark import artifact_stats, benchmark_model, speedup_table
from onnxbench.data import generate_loans
from onnxbench.export import OnnxPredictor, save_onnx, to_onnx
from onnxbench.parity import check_parity
from onnxbench.train import MODEL_NAMES, split, train_model


def run(
    rows: int,
    seed: int,
    out_dir: Path,
    artifacts_dir: Path,
    batch_sizes: tuple[int, ...],
    repeats_scale: float = 1.0,
    models: tuple[str, ...] = MODEL_NAMES,
) -> dict[str, object]:
    df = generate_loans(rows, seed)
    train, test = split(df, seed)

    quality, parity, latency, artifacts = [], [], [], []
    for name in models:
        trained = train_model(name, train, test, seed)
        onnx_model = to_onnx(trained.pipeline, name=name)
        save_onnx(onnx_model, artifacts_dir / f"{name}.onnx")
        onnx_bytes = onnx_model.SerializeToString()
        predictor = OnnxPredictor(onnx_bytes)

        p = check_parity(name, trained.pipeline, predictor, test)
        quality.append({"model": name, "test_auc": round(trained.test_auc, 4)})
        parity.append(p.to_dict())
        artifacts.append(artifact_stats(name, trained.pipeline, onnx_bytes).to_dict())
        latency += benchmark_model(
            name, trained.pipeline, predictor, test, batch_sizes, repeats_scale
        )
        print(f"[{name}] AUC={trained.test_auc:.4f} parity_max_diff={p.max_abs_diff:.2e} "
              f"labels_agree={p.label_agreement:.4%} passed={p.passed}")

    speed = speedup_table(latency)
    summary = {
        "config": {"rows": rows, "seed": seed, "batch_sizes": list(batch_sizes)},
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "onnxruntime": ort.__version__,
            "machine": platform.machine(),
        },
        "quality": quality,
        "parity": parity,
        "artifacts": artifacts,
        "latency": [r.to_dict() for r in latency],
        "speedup": speed.round(4).to_dict(orient="records"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "report.md").write_text(render_report(summary, speed))
    return summary


def render_report(summary: dict[str, object], speed: pd.DataFrame) -> str:
    env = summary["environment"]
    lines = [
        "# ONNX vs scikit-learn benchmark",
        "",
        f"Data: {summary['config']['rows']} synthetic rows, seed {summary['config']['seed']}. "
        f"Python {env['python']}, scikit-learn {env['sklearn']}, onnxruntime {env['onnxruntime']}"
        f", {env['machine']}, single thread.",
        "",
        "## Model quality and parity (hold-out set)",
        "",
        pd.DataFrame(summary["quality"]).merge(pd.DataFrame(summary["parity"]), on="model")
        .to_markdown(index=False, floatfmt=".3g"),
        "",
        "## Artifacts",
        "",
        pd.DataFrame(summary["artifacts"]).to_markdown(index=False, floatfmt=".1f"),
        "",
        "## Median latency per call (ms) and speed-up",
        "",
        speed.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 1024])
    parser.add_argument("--repeats-scale", type=float, default=1.0)
    args = parser.parse_args(argv)

    summary = run(args.rows, args.seed, args.out, args.artifacts, tuple(args.batch_sizes),
                  args.repeats_scale)
    failed = [p["model"] for p in summary["parity"] if not p["passed"]]
    print((args.out / "report.md").read_text())
    if failed:
        print(f"PARITY GATE FAILED for: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
