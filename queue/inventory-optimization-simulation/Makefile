.PHONY: install test lint run clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

run:
	PYTHONPATH=src python -m invsim.pipeline --n-skus 40 --reps 300 --seed 42

clean:
	rm -rf data reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
