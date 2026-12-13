.PHONY: install test lint run clean

install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

run:
	PYTHONPATH=src python -m scd2 run --customers 1000 --days 30 --db data/warehouse.duckdb

clean:
	rm -rf data .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
