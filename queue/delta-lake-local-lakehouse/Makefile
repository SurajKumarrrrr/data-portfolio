.PHONY: install test lint run clean

install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

run:
	python -m lakehouse.pipeline --days 7 --base-dir data

clean:
	rm -rf data .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
