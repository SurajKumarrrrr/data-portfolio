.PHONY: install test lint run generate clean

install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

generate:
	PYTHONPATH=src python -m gtfs_transit generate

run:
	PYTHONPATH=src python -m gtfs_transit run

clean:
	rm -rf data reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
