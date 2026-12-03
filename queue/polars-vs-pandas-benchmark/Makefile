PY ?= python
ROWS ?= 100000,1000000,5000000
REPEATS ?= 5

.PHONY: install test lint run quick clean

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

lint:
	ruff check .

run:
	PYTHONPATH=src $(PY) -m pdbench.cli --rows $(ROWS) --repeats $(REPEATS)

quick:
	PYTHONPATH=src $(PY) -m pdbench.cli --rows 100000 --repeats 3

clean:
	rm -rf data results .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
