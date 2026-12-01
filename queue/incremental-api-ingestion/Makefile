.PHONY: install test lint run serve clean

install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

run:
	PYTHONPATH=src python -m ingest.demo

serve:
	PYTHONPATH=src python -m ingest.server --port 8000

clean:
	rm -rf data/ .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
