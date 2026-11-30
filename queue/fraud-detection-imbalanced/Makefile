install:
	pip install -r requirements.txt

test:
	ruff check .
	pytest -q

run:
	PYTHONPATH=src python -m fraud_detection --out reports

.PHONY: install test run
