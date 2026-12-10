terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
  }

  # Partial backend configuration: pass bucket/key/region/dynamodb_table at
  # init time with `terraform init -backend-config=backend.hcl`.
  # CI runs `terraform init -backend=false`, so no AWS account is needed there.
  backend "s3" {}
}
