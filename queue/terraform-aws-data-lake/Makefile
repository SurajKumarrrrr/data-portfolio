install:
	pip install -r requirements.txt

lint:
	ruff check .

test:
	pytest -q

scan:
	checkov --config-file .checkov.yaml

run:
	python -m scripts.run_local_pipeline --data-dir data

# Needs Terraform >= 1.6 locally; no AWS credentials required for these two.
tf-check:
	cd terraform && terraform fmt -check -recursive && terraform init -backend=false && terraform validate

# Needs AWS credentials and a backend.hcl (see terraform/backend.hcl.example).
plan:
	cd terraform && terraform init -backend-config=backend.hcl && terraform plan -out=tfplan

clean:
	rm -rf data .pytest_cache .ruff_cache
	find . -name __pycache__ -prune -exec rm -rf {} +

.PHONY: install lint test scan run tf-check plan clean
