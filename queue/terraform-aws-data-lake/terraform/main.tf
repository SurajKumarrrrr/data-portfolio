data "aws_caller_identity" "current" {}

data "aws_region" "current" {}

locals {
  name_prefix = "${var.project}-${var.environment}"
  account_id  = data.aws_caller_identity.current.account_id
}

# One customer-managed key encrypts the data buckets, the Glue catalog,
# Glue job logs/bookmarks and Athena query results.
data "aws_iam_policy_document" "kms" {
  # In a key policy "*" means "this key", and the root-account statement is the
  # AWS default that keeps the key manageable through IAM.
  #checkov:skip=CKV_AWS_109:Key policy - resource "*" refers to the key itself
  #checkov:skip=CKV_AWS_111:Key policy - resource "*" refers to the key itself
  #checkov:skip=CKV_AWS_356:Key policy - resource "*" refers to the key itself
  statement {
    sid       = "AccountAdministration"
    actions   = ["kms:*"]
    resources = ["*"]

    principals {
      type        = "AWS"
      identifiers = ["arn:aws:iam::${local.account_id}:root"]
    }
  }

  statement {
    sid = "AllowCloudWatchLogsForGlue"
    actions = [
      "kms:Encrypt",
      "kms:Decrypt",
      "kms:ReEncrypt*",
      "kms:GenerateDataKey*",
      "kms:DescribeKey",
    ]
    resources = ["*"]

    principals {
      type        = "Service"
      identifiers = ["logs.${data.aws_region.current.name}.amazonaws.com"]
    }

    condition {
      test     = "ArnLike"
      variable = "kms:EncryptionContext:aws:logs:arn"
      values   = ["arn:aws:logs:${data.aws_region.current.name}:${local.account_id}:*"]
    }
  }
}

resource "aws_kms_key" "lake" {
  description             = "${local.name_prefix} data lake key"
  enable_key_rotation     = true
  deletion_window_in_days = 30
  policy                  = data.aws_iam_policy_document.kms.json
}

resource "aws_kms_alias" "lake" {
  name          = "alias/${local.name_prefix}-lake"
  target_key_id = aws_kms_key.lake.key_id
}

module "storage" {
  source = "./modules/storage"

  name_prefix        = local.name_prefix
  account_id         = local.account_id
  kms_key_arn        = aws_kms_key.lake.arn
  raw_retention_days = var.raw_retention_days
}

module "catalog" {
  source = "./modules/catalog"

  name_prefix         = local.name_prefix
  kms_key_arn         = aws_kms_key.lake.arn
  raw_bucket          = module.storage.bucket_names["raw"]
  curated_bucket      = module.storage.bucket_names["curated"]
  raw_bucket_arn      = module.storage.bucket_arns["raw"]
  curated_bucket_arn  = module.storage.bucket_arns["curated"]
  glue_script_path    = "${path.root}/../glue_jobs/clean_trips.py"
  schema_path         = "${path.root}/../schemas/curated_trips.json"
  etl_schedule        = var.etl_schedule
  catalog_database_id = replace(local.name_prefix, "-", "_")
}

module "query" {
  source = "./modules/query"

  name_prefix          = local.name_prefix
  kms_key_arn          = aws_kms_key.lake.arn
  results_bucket       = module.storage.bucket_names["athena-results"]
  database_name        = module.catalog.database_name
  bytes_scanned_cutoff = var.athena_bytes_scanned_cutoff
  sql_dir              = "${path.root}/../sql"
}
