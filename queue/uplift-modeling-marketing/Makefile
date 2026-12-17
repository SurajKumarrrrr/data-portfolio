.PHONY: install test lint run clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

run:
	PYTHONPATH=src python -m uplift.pipeline --n 50000 --seed 42 --out reports

clean:
	rm -rf reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
