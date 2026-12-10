variable "aws_region" {
  description = "AWS region for all resources. Frankfurt by default."
  type        = string
  default     = "eu-central-1"
}

variable "project" {
  description = "Short project name, used as a prefix for resource names."
  type        = string
  default     = "bikelake"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,20}$", var.project))
    error_message = "project must be 3-21 chars of lowercase letters, digits and hyphens."
  }
}

variable "environment" {
  description = "Deployment stage."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of dev, staging, prod."
  }
}

variable "owner" {
  description = "Owner tag applied to every resource."
  type        = string
  default     = "suraj"
}

variable "raw_retention_days" {
  description = "Days after which raw landing files are expired."
  type        = number
  default     = 90

  validation {
    condition     = var.raw_retention_days >= 7
    error_message = "raw_retention_days must be at least 7."
  }
}

variable "athena_bytes_scanned_cutoff" {
  description = "Per-query scan limit for the Athena workgroup, in bytes (cost guardrail)."
  type        = number
  default     = 1073741824
}

variable "etl_schedule" {
  description = "Glue trigger schedule (AWS cron syntax, UTC)."
  type        = string
  default     = "cron(15 3 * * ? *)"
}
