.PHONY: install test lint run check clean

WAREHOUSE := examples/warehouse
CLI := PYTHONPATH=src python -m collineage

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

# Lineage report, impact analysis, DuckDB cross-check and both example PR checks.
run:
	$(CLI) build $(WAREHOUSE) --out reports \
		--focus mart_revenue_daily.revenue dim_customers.customer_segment
	$(CLI) impact $(WAREHOUSE) raw.orders.shipping_cost --out reports/impact_shipping_cost.md
	$(CLI) verify $(WAREHOUSE)
	$(CLI) check --base $(WAREHOUSE) --overlay examples/changes/additive \
		--strict --out reports/check_additive.md
	@echo "--- breaking PR: this check is expected to FAIL (exit 1) ---"
	! $(CLI) check --base $(WAREHOUSE) --overlay examples/changes/breaking \
		--out reports/check_breaking.md

# Use in CI on a real repo: compare the PR checkout with the base branch checkout.
check:
	$(CLI) check --base $(BASE) --head $(HEAD) --out reports/lineage_check.md

clean:
	rm -rf reports .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
