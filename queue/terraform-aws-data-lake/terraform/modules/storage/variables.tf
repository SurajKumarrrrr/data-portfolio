variable "name_prefix" {
  description = "Prefix for bucket names, e.g. bikelake-dev."
  type        = string
}

variable "account_id" {
  description = "AWS account ID, appended to bucket names for global uniqueness."
  type        = string
}

variable "kms_key_arn" {
  description = "KMS key used for SSE-KMS on the data buckets."
  type        = string
}

variable "raw_retention_days" {
  description = "Expire raw landing files after this many days."
  type        = number
}
