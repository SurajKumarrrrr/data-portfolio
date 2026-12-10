output "workgroup_name" {
  description = "Athena workgroup name."
  value       = aws_athena_workgroup.lake.name
}

output "named_queries" {
  description = "Saved Athena queries, keyed by file name."
  value       = sort(keys(aws_athena_named_query.this))
}
