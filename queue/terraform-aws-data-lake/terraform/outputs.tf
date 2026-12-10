output "bucket_names" {
  description = "S3 bucket name per lake zone."
  value       = module.storage.bucket_names
}

output "glue_database" {
  description = "Glue Data Catalog database holding the lake tables."
  value       = module.catalog.database_name
}

output "glue_job_name" {
  description = "Name of the Glue job that turns raw CSV into curated Parquet."
  value       = module.catalog.job_name
}

output "athena_workgroup" {
  description = "Athena workgroup with enforced encryption and scan limits."
  value       = module.query.workgroup_name
}

output "kms_key_arn" {
  description = "ARN of the customer-managed key used across the lake."
  value       = aws_kms_key.lake.arn
}
