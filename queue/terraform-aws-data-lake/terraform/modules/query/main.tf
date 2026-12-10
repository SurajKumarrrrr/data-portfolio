locals {
  # Every .sql file in sql/ becomes a saved Athena query; the same files are
  # executed locally against DuckDB in CI (scripts/run_local_queries.py).
  sql_files = fileset(var.sql_dir, "*.sql")
}

resource "aws_athena_workgroup" "lake" {
  name          = "${var.name_prefix}-analytics"
  description   = "Analyst workgroup with enforced encryption and scan limits"
  force_destroy = false

  configuration {
    enforce_workgroup_configuration    = true
    publish_cloudwatch_metrics_enabled = true
    bytes_scanned_cutoff_per_query     = var.bytes_scanned_cutoff

    result_configuration {
      output_location = "s3://${var.results_bucket}/results/"

      encryption_configuration {
        encryption_option = "SSE_KMS"
        kms_key_arn       = var.kms_key_arn
      }
    }
  }
}

resource "aws_athena_named_query" "this" {
  for_each = local.sql_files

  name        = trimsuffix(each.value, ".sql")
  description = "Managed by Terraform from sql/${each.value}"
  workgroup   = aws_athena_workgroup.lake.id
  database    = var.database_name
  query       = file("${var.sql_dir}/${each.value}")
}
