output "database_name" {
  description = "Glue database name."
  value       = aws_glue_catalog_database.lake.name
}

output "job_name" {
  description = "Glue ETL job name."
  value       = aws_glue_job.clean_trips.name
}

output "glue_role_arn" {
  description = "IAM role assumed by the Glue job."
  value       = aws_iam_role.glue.arn
}
