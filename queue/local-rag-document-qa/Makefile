PYTHON ?= python
export PYTHONPATH := src

.PHONY: install test lint pdfs index evaluate run clean

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:
	ruff check .
	ruff format --check .

test:
	$(PYTHON) -m pytest -q

pdfs:
	$(PYTHON) -m ragqa build-pdfs

index: pdfs
	$(PYTHON) -m ragqa index

evaluate: index
	$(PYTHON) -m ragqa evaluate

run: evaluate
	$(PYTHON) -m ragqa ask "Wie lange werden die täglichen Backups aufbewahrt?" --show-context

clean:
	rm -rf artifacts data/pdfs .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
