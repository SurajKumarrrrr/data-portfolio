.PHONY: install test lint run quick clean

install:
	pip install -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest -q

run:
	PYTHONPATH=src python -m recsys.pipeline --out output

quick:
	PYTHONPATH=src python -m recsys.pipeline --out output --quick

clean:
	rm -rf output .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
