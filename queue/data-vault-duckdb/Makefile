.PHONY: install test lint run clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

run:
	PYTHONPATH=src python -m datavault.pipeline --days 14 --seed 42 --db data/vault.duckdb --out reports

clean:
	rm -rf data reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
