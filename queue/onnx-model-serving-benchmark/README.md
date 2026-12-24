# onnx-model-serving-benchmark

Export scikit-learn pipelines to ONNX, prove the export is numerically faithful with a parity gate, measure how much faster onnxruntime is than native scikit-learn, and serve the ONNX model with FastAPI.

[![CI](https://github.com/SurajKumarrrrr/onnx-model-serving-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/onnx-model-serving-benchmark/actions/workflows/ci.yml)

## Problem

A model that scores well in a notebook still has to be shipped. Pickled scikit-learn pipelines are tied to the exact library versions they were trained with, pull the whole training stack into the serving image, and spend most of a single-row prediction in Python overhead rather than maths. ONNX fixes this by giving you a portable, versioned graph that a small C++ runtime executes. The catch is that you have to prove the converted model makes the same predictions, and you have to measure whether it is really faster for *your* batch sizes.

## Approach

```mermaid
flowchart LR
    A[Synthetic loan data<br/>fixed seed] --> B[Train 3 sklearn pipelines<br/>ColumnTransformer + clf]
    B --> C[skl2onnx export<br/>named per-column inputs]
    C --> D{Parity gate<br/>max abs diff ≤ 1e-4<br/>100% label agreement}
    D -- fail --> X[exit 1 / CI red]
    D -- pass --> E[Latency benchmark<br/>batch 1 / 32 / 1024]
    D -- pass --> F[artifacts/*.onnx]
    F --> G[FastAPI /predict<br/>onnxruntime only]
    E --> H[reports/report.md + results.json]
```

- **Data**: `data.py` generates a 20 000-row loan-default dataset (7 numeric and 3 categorical features, label from a hand-written logistic model with one non-linear interaction). **The data is synthetic.** The AUC values below describe this generator, not real borrowers.
- **Models**: logistic regression (with `StandardScaler`), random forest (200 trees, depth 12) and gradient boosting (150 trees, depth 3). All three use the same `OneHotEncoder(handle_unknown="ignore")`.
- **Export**: `skl2onnx` with one named ONNX input per column (`FloatTensorType` for numerics, `StringTensorType` for categoricals), ZipMap off so probabilities come back as a plain tensor, and `onnx.checker` run on every graph.
- **Parity gate** (`parity.py`): compares positive-class probabilities and labels on the 4 000-row hold-out set. Any model with a max absolute difference above 1e-4, or a single flipped label, fails `make run` with exit code 1, so CI goes red. A test checks that the gate actually fails when the wrong ONNX file is paired with a model.
- **Benchmark** (`benchmark.py`): median and p95 latency per call after warm-up, with both runtimes pinned to **one thread**. Three variants: `sklearn` (`predict_proba` on a DataFrame), `onnx` (`session.run` on pre-built numpy feeds, i.e. pure runtime cost) and `onnx+feeds` (DataFrame → feeds conversion included, i.e. what the API actually pays).
- **Serving** (`api.py`): FastAPI app factory, Pydantic v2 validation (value ranges, `Literal` categories, `extra="forbid"`, batch ≤ 1000, threshold in (0, 1)), `/health`, `/model-info`, `/predict`. `runtime.py` holds the inference code and has no scikit-learn or skl2onnx imports. A test enforces this, so the Docker runtime stage ships without the training stack.

## Results

Produced by `make run` (20 000 rows, seed 42) on the build sandbox: Python 3.13, scikit-learn 1.9.1, onnxruntime 1.29.0, x86_64, single thread. Latencies depend on hardware; the ratios are the useful part. CI regenerates `reports/report.md` on every push.

**Quality and parity (hold-out, 4 000 rows)**

| model | test AUC | max abs prob diff | mean abs prob diff | label agreement |
|---|---:|---:|---:|---:|
| logreg | 0.783 | 1.05e-07 | 1.96e-08 | 100% |
| random_forest | 0.771 | 5.64e-07 | 5.19e-08 | 100% |
| gradient_boosting | 0.778 | 2.64e-07 | 3.6e-08 | 100% |

**Median latency per call (ms)**

| model | batch | sklearn | onnx | onnx+feeds | speed-up (onnx) | speed-up (onnx+feeds) |
|---|---:|---:|---:|---:|---:|---:|
| logreg | 1 | 2.146 | 0.013 | 0.197 | 171× | 10.9× |
| logreg | 32 | 2.198 | 0.020 | 0.226 | 110× | 9.7× |
| logreg | 1024 | 2.557 | 0.185 | 0.480 | 13.8× | 5.3× |
| random_forest | 1 | 8.677 | 0.018 | 0.220 | 473× | 39.4× |
| random_forest | 32 | 10.824 | 0.955 | 1.324 | 11.3× | 8.2× |
| random_forest | 1024 | 29.957 | 16.829 | 17.382 | 1.8× | 1.7× |
| gradient_boosting | 1 | 1.964 | 0.014 | 0.197 | 142× | 10.0× |
| gradient_boosting | 32 | 2.060 | 0.067 | 0.279 | 30.7× | 7.4× |
| gradient_boosting | 1024 | 3.838 | 2.434 | 2.764 | 1.6× | 1.4× |

**Artifacts**

| model | pickle (KB) | ONNX (KB) | pickle load (ms) | ONNX session load (ms) |
|---|---:|---:|---:|---:|
| logreg | 2.7 | 1.7 | 0.0 | 0.5 |
| random_forest | 19 164 | 9 383 | 5.6 | 101.2 |
| gradient_boosting | 204 | 82 | 1.4 | 1.4 |

What this shows:

1. **Single-row latency is where ONNX wins most.** Native scikit-learn costs about 2 ms per call no matter the model, because pandas column selection, `ColumnTransformer` dispatch and input validation dominate. onnxruntime does the same work in 13–18 µs.
2. **Feature conversion becomes the bottleneck after export.** With the DataFrame → numpy conversion included, single-row latency is about 0.2 ms. That is 10–40× faster than sklearn, but more than 90% of it is now Python glue. The next optimisation is building feeds straight from the JSON payload, not tuning the model.
3. **For large batches the gap almost closes for tree ensembles** (1.4–1.8× at 1 024 rows): sklearn's vectorised tree traversal is already efficient. The linear model keeps a 5–14× lead.
4. **Parity is about 1e-7, not "close enough".** Tree models get raw numerics instead of scaled ones. sklearn trees already compare in float32, so the split decisions match ONNX exactly. The only remaining error is float32 rounding when leaf values are summed.
5. **Trade-off**: the 200-tree forest ONNX file is half the size of the pickle but takes about 100 ms to load into a session (graph optimisation), versus 6 ms to unpickle. That doesn't matter for a long-running service, but it does for cold-start serverless.

Live check of the server (`make serve`), one applicant: `{"default_probability": 0.2317, "default": false}` with `inference_ms ≈ 1.0` measured inside the request handler.

## How to run

```bash
make install        # pip install -r requirements.txt
make test           # 35 pytest tests, ~5 s, no network needed
make run            # train → export → parity gate → benchmark → reports/report.md
make serve          # uvicorn on :8000, serves artifacts/gradient_boosting.onnx

curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "instances": [{"age": 35, "income": 42000, "loan_amount": 15000, "credit_score": 640,
                 "months_employed": 48, "num_open_accounts": 3, "debt_to_income": 0.42,
                 "employment_type": "salaried", "region": "south", "purpose": "car"}],
  "threshold": 0.5}'
```

Docker (multi-stage: the builder trains and exports, the runtime stage contains only onnxruntime + FastAPI): `make docker && docker run -p 8000:8000 onnx-loan-scoring`. The Dockerfile was not built in the sandbox where this project was written (no Docker daemon there). The runtime import boundary it depends on is covered by a test.

Options: `python -m onnxbench.pipeline --rows 50000 --batch-sizes 1 8 64 512 --repeats-scale 2`.

## Project structure

```
src/onnxbench/
  data.py        deterministic synthetic loan dataset
  train.py       sklearn pipelines (ColumnTransformer + 3 classifiers), AUC
  export.py      skl2onnx conversion, named inputs, ZipMap off, checker
  runtime.py     OnnxPredictor + DataFrame→feeds (no sklearn imports)
  parity.py      parity report + pass/fail gate
  benchmark.py   timing harness, latency summary, artifact size/load stats
  pipeline.py    end-to-end CLI, writes reports/results.json + report.md
  api.py         FastAPI app factory with Pydantic validation
tests/           35 tests: data, parity (incl. negative case), benchmark, API, e2e
Dockerfile       two-stage build: train/export → slim onnxruntime image
```

## What I'd do next

- Build ONNX feeds straight from the validated Pydantic objects, so no pandas runs on the hot path (this is the 0.18 ms that is left).
- Add dynamic INT8 quantisation and `onnxruntime` thread sweeps, and report accuracy vs latency.
- Run a load test (locust/k6) against the containerised service for p99 under concurrency, not just in-process timings.
- Store the parity report and the model hash in the model registry next to the ONNX file, so a deploy can verify which export passed the gate.
- Compare against `HistGradientBoostingClassifier`, LightGBM (via onnxmltools) and Treelite.

## Interview notes

- **Why ONNX?** It decouples training and serving: the serving image needs no scikit-learn, the artifact is versioned by opset rather than by pickle internals, and single-row latency dropped from about 2 ms to about 0.2 ms end to end in this benchmark.
- **How I know the export is correct:** an automated parity gate on the hold-out set (max abs diff ≤ 1e-4, 100% label agreement) that fails the pipeline and CI. A negative test proves the gate can fail. Unknown categories are tested too, because `handle_unknown="ignore"` is a classic place for runtimes to disagree.
- **float32 design decision:** ONNX trees use float32 thresholds. I keep numerics unscaled for tree models and store inputs as float32, so both runtimes see identical values and make identical splits. Parity ends up around 1e-7 instead of the occasional flipped label.
- **Benchmark honesty:** both runtimes run on one thread with warm-up and median/p95, and I report runtime-only and end-to-end numbers separately. The end-to-end view showed that data conversion, not the model, is now the bottleneck, and that tree ensembles at large batch sizes gain only about 1.5×.
- **Serving robustness:** an app factory for testability, strict Pydantic schemas (ranges, enums, no extra fields, batch cap), fail-fast startup if the model file is missing, and a test that keeps the serving path free of training dependencies.
