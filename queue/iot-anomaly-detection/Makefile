.PHONY: install test lint run clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

run:
	iot-anomaly --out reports --plot-machine M03

clean:
	rm -rf data reports .pytest_cache .ruff_cache .coverage build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
