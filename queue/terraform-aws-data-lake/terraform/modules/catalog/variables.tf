variable "name_prefix" {
  description = "Prefix for resource names, e.g. bikelake-dev."
  type        = string
}

variable "catalog_database_id" {
  description = "Glue database name (underscores only, Athena-friendly)."
  type        = string
}

variable "kms_key_arn" {
  description = "KMS key for catalog metadata, job logs, bookmarks and job output."
  type        = string
}

variable "raw_bucket" {
  description = "Name of the raw landing bucket."
  type        = string
}

variable "raw_bucket_arn" {
  description = "ARN of the raw landing bucket."
  type        = string
}

variable "curated_bucket" {
  description = "Name of the curated Parquet bucket."
  type        = string
}

variable "curated_bucket_arn" {
  description = "ARN of the curated Parquet bucket."
  type        = string
}

variable "glue_script_path" {
  description = "Local path of the Glue job script uploaded to S3."
  type        = string
}

variable "schema_path" {
  description = "Local path of the shared curated-table schema (JSON)."
  type        = string
}

variable "etl_schedule" {
  description = "Glue trigger schedule (AWS cron syntax, UTC)."
  type        = string
}
