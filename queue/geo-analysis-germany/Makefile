install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

# Synthetic, deterministic data -> analysis -> outputs/
run:
	python -m geoanalysis.pipeline --source synthetic --out outputs

# Real data (needs internet): BKG VG250-EW districts + OSM services, then analyse them
real:
	python scripts/download_data.py --out data/real
	python -m geoanalysis.pipeline --source data/real --out outputs/real

clean:
	rm -rf data outputs .pytest_cache .ruff_cache
	find . -name __pycache__ -prune -exec rm -rf {} +

.PHONY: install lint test run real clean
