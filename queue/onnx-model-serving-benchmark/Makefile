.PHONY: install test lint run serve docker clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

run:
	PYTHONPATH=src python -m onnxbench.pipeline --rows 20000 --seed 42

serve:
	PYTHONPATH=src uvicorn onnxbench.api:app --host 0.0.0.0 --port 8000

docker:
	docker build -t onnx-loan-scoring .

clean:
	rm -rf reports artifacts .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
