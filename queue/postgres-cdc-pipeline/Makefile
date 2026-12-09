.PHONY: install lint test db run demo clean

export PG_DSN ?= postgresql://postgres:postgres@localhost:5432/postgres

install:
	pip install -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest -q

db:
	docker compose up -d --wait postgres

run: db
	PYTHONPATH=src python -m cdc demo

clean:
	rm -rf output .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
