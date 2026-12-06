.PHONY: install test lint run sample-data evaluate clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

sample-data:
	python scripts/make_sample_data.py

run: sample-data
	dataprof data/orders.csv -o reports/orders_profile.html --json reports/orders_profile.json

evaluate:
	python scripts/evaluate_alerts.py

clean:
	rm -rf data reports .pytest_cache .ruff_cache .coverage build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
