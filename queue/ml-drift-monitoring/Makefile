.PHONY: install test lint run false-alarms clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

run:
	PYTHONPATH=src python -m driftwatch demo --out reports --config config/thresholds.toml

false-alarms:
	PYTHONPATH=src python -m driftwatch false-alarms --config config/thresholds.toml --batch-size 3000
	PYTHONPATH=src python -m driftwatch false-alarms --config config/thresholds.toml --batch-size 200

clean:
	rm -rf data reports .pytest_cache .ruff_cache build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
