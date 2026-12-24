# Two-stage image: train + export in the builder, ship only onnxruntime-side deps at runtime.
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
RUN PYTHONPATH=src python -m onnxbench.pipeline --rows 20000 --seed 42 --repeats-scale 0.05

FROM python:3.11-slim
WORKDIR /app
# The serving image needs no scikit-learn / skl2onnx: only onnxruntime + the API stack.
RUN pip install --no-cache-dir "numpy>=1.26,<3" "pandas>=2.1,<4" "onnx>=1.16,<2" \
    "onnxruntime>=1.18,<2" "fastapi>=0.110,<1" "uvicorn>=0.29,<1"
COPY src/onnxbench/__init__.py src/onnxbench/data.py src/onnxbench/runtime.py src/onnxbench/api.py src/onnxbench/
COPY --from=builder /app/artifacts/gradient_boosting.onnx artifacts/gradient_boosting.onnx
ENV PYTHONPATH=src ONNX_MODEL_PATH=artifacts/gradient_boosting.onnx
EXPOSE 8000
CMD ["uvicorn", "onnxbench.api:app", "--host", "0.0.0.0", "--port", "8000"]
