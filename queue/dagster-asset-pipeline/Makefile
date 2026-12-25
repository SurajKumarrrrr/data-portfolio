.PHONY: install test lint run ui clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

# 28-day backfill through Dagster's in-process executor, writes reports/summary.md
run:
	PYTHONPATH=src python -m bikeflow.pipeline --start 2026-06-01 --days 28 --seed 42

# Dagster UI with asset graph, partitions, checks and schedules at http://localhost:3000
ui:
	PYTHONPATH=src dagster dev -m bikeflow.definitions

clean:
	rm -rf reports artifacts .pytest_cache .ruff_cache .dagster_home tmp*
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
