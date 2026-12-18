.PHONY: install test lint run clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

run:
	PYTHONPATH=src python -m s3etl.simulate --seed 42 --days 7 --out reports

clean:
	rm -rf reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
