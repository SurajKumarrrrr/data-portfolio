.PHONY: install test lint run check clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

run:
	PYTHONPATH=src python -m pipeobs demo --db data/demo.db --out reports

check:
	PYTHONPATH=src python -m pipeobs check --db data/demo.db --now 2026-11-29T12:00:00+00:00

clean:
	rm -rf data reports .pytest_cache .ruff_cache build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
