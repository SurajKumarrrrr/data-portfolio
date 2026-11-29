install:
	pip install -r requirements.txt

test:
	ruff check .
	pytest -q

run:
	PYTHONPATH=src python -m rfm_segmentation --customers 4000 --seed 42 --out reports

.PHONY: install test run
