.PHONY: install test lint run run-nodvc experiments metrics clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

# Full pipeline with DVC caching: only stages whose deps/params changed are re-run.
run:
	dvc repro
	dvc metrics show

# Same stages, executed from dvc.yaml in order, without DVC (no caching).
run-nodvc:
	PYTHONPATH=src python -m dvcml.run_all

experiments:
	bash scripts/run_experiments.sh

metrics:
	dvc metrics diff --md

clean:
	rm -rf data models reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
