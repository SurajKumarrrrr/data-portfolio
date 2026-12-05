.PHONY: install test lint check run clean

install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

check:
	python -m datacontracts check

run:
	python -m datacontracts run --n 10000 --seed 42 --defect-rate 0.05 --out output

clean:
	rm -rf output .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
