variable "name_prefix" {
  description = "Prefix for resource names, e.g. bikelake-dev."
  type        = string
}

variable "kms_key_arn" {
  description = "KMS key used to encrypt Athena query results."
  type        = string
}

variable "results_bucket" {
  description = "Bucket that receives Athena query results."
  type        = string
}

variable "database_name" {
  description = "Default Glue database for the saved queries."
  type        = string
}

variable "bytes_scanned_cutoff" {
  description = "Per-query scan limit in bytes (minimum 10 MB)."
  type        = number

  validation {
    condition     = var.bytes_scanned_cutoff >= 10485760
    error_message = "Athena requires bytes_scanned_cutoff_per_query >= 10485760."
  }
}

variable "sql_dir" {
  description = "Directory containing the .sql files to publish as named queries."
  type        = string
}
