.PHONY: install test lint run clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

run:
	PYTHONPATH=src python -m pitfs demo --out reports

online:
	PYTHONPATH=src python -m pitfs get-online 1 2 3 --now 2026-01-01T00:00:00

clean:
	rm -rf data reports .pytest_cache .ruff_cache build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
