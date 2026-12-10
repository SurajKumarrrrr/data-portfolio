output "bucket_names" {
  description = "Bucket name per zone (raw, curated, athena-results, logs)."
  value       = { for k, b in aws_s3_bucket.this : k => b.bucket }
}

output "bucket_arns" {
  description = "Bucket ARN per zone."
  value       = { for k, b in aws_s3_bucket.this : k => b.arn }
}
