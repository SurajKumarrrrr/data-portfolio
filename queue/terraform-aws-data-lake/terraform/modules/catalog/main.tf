data "aws_caller_identity" "current" {}

data "aws_region" "current" {}

locals {
  # The curated schema is shared with the Python ETL (schemas/curated_trips.json),
  # so the Glue table and the job output cannot drift apart silently.
  curated_schema = jsondecode(file(var.schema_path))
  log_group_arn  = "arn:aws:logs:${data.aws_region.current.name}:${data.aws_caller_identity.current.account_id}:log-group:/aws-glue/*"
  script_key     = "_artifacts/glue/clean_trips.py"
}

# ---------------------------------------------------------------------------
# Data Catalog
# ---------------------------------------------------------------------------

# Account/region-wide setting: encrypts all catalog metadata with the lake key.
resource "aws_glue_data_catalog_encryption_settings" "this" {
  data_catalog_encryption_settings {
    connection_password_encryption {
      return_connection_password_encrypted = true
      aws_kms_key_id                       = var.kms_key_arn
    }

    encryption_at_rest {
      catalog_encryption_mode = "SSE-KMS"
      sse_aws_kms_key_id      = var.kms_key_arn
    }
  }
}

resource "aws_glue_catalog_database" "lake" {
  name        = var.catalog_database_id
  description = "Bike-sharing data lake (${var.name_prefix})"
}

# Raw zone: CSV exactly as delivered, every column a string.
resource "aws_glue_catalog_table" "raw_trips" {
  name          = "raw_trips"
  database_name = aws_glue_catalog_database.lake.name
  table_type    = "EXTERNAL_TABLE"
  description   = "Raw trip CSVs, one folder per delivery date"

  parameters = {
    "classification"            = "csv"
    "skip.header.line.count"    = "1"
    "projection.enabled"        = "true"
    "projection.dt.type"        = "date"
    "projection.dt.format"      = "yyyy-MM-dd"
    "projection.dt.range"       = "2024-01-01,NOW"
    "storage.location.template" = "s3://${var.raw_bucket}/trips/dt=$${dt}/"
  }

  partition_keys {
    name = "dt"
    type = "string"
  }

  storage_descriptor {
    location      = "s3://${var.raw_bucket}/trips/"
    input_format  = "org.apache.hadoop.mapred.TextInputFormat"
    output_format = "org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat"

    ser_de_info {
      serialization_library = "org.apache.hadoop.hive.serde2.OpenCSVSerde"

      parameters = {
        "separatorChar" = ","
        "quoteChar"     = "\""
      }
    }

    dynamic "columns" {
      for_each = local.curated_schema.raw_columns
      content {
        name = columns.value
        type = "string"
      }
    }
  }
}

# Curated zone: typed Parquet, partitioned by trip start date.
# Partition projection means no crawler and no MSCK REPAIR are needed.
resource "aws_glue_catalog_table" "trips" {
  name          = "trips"
  database_name = aws_glue_catalog_database.lake.name
  table_type    = "EXTERNAL_TABLE"
  description   = "Validated bike-sharing trips (Parquet, partitioned by dt)"

  parameters = {
    "classification"            = "parquet"
    "parquet.compression"       = "SNAPPY"
    "projection.enabled"        = "true"
    "projection.dt.type"        = "date"
    "projection.dt.format"      = "yyyy-MM-dd"
    "projection.dt.range"       = "2024-01-01,NOW"
    "storage.location.template" = "s3://${var.curated_bucket}/trips/dt=$${dt}/"
  }

  partition_keys {
    name = "dt"
    type = "string"
  }

  storage_descriptor {
    location      = "s3://${var.curated_bucket}/trips/"
    input_format  = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat"
    output_format = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat"

    ser_de_info {
      serialization_library = "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"
    }

    dynamic "columns" {
      for_each = local.curated_schema.columns
      content {
        name    = columns.value.name
        type    = columns.value.type
        comment = columns.value.comment
      }
    }
  }
}

# ---------------------------------------------------------------------------
# Glue ETL job
# ---------------------------------------------------------------------------

resource "aws_s3_object" "glue_script" {
  bucket                 = var.curated_bucket
  key                    = local.script_key
  source                 = var.glue_script_path
  source_hash            = filemd5(var.glue_script_path)
  server_side_encryption = "aws:kms"
  kms_key_id             = var.kms_key_arn
}

data "aws_iam_policy_document" "glue_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["glue.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "glue" {
  name               = "${var.name_prefix}-glue-etl"
  assume_role_policy = data.aws_iam_policy_document.glue_assume.json
}

# Least privilege: read raw, read/write curated, use the lake key, write logs.
data "aws_iam_policy_document" "glue" {
  statement {
    sid       = "ListLakeBuckets"
    actions   = ["s3:ListBucket"]
    resources = [var.raw_bucket_arn, var.curated_bucket_arn]
  }

  statement {
    sid       = "ReadRaw"
    actions   = ["s3:GetObject"]
    resources = ["${var.raw_bucket_arn}/trips/*"]
  }

  statement {
    sid       = "ReadScript"
    actions   = ["s3:GetObject"]
    resources = ["${var.curated_bucket_arn}/${local.script_key}"]
  }

  statement {
    sid     = "WriteCurated"
    actions = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = [
      "${var.curated_bucket_arn}/trips/*",
      "${var.curated_bucket_arn}/quarantine/*",
    ]
  }

  statement {
    sid       = "UseLakeKey"
    actions   = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey"]
    resources = [var.kms_key_arn]
  }

  statement {
    sid = "WriteJobLogs"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
      "logs:AssociateKmsKey",
    ]
    resources = [local.log_group_arn, "${local.log_group_arn}:*"]
  }
}

resource "aws_iam_role_policy" "glue" {
  name   = "${var.name_prefix}-glue-etl"
  role   = aws_iam_role.glue.id
  policy = data.aws_iam_policy_document.glue.json
}

resource "aws_glue_security_configuration" "this" {
  name = "${var.name_prefix}-glue"

  encryption_configuration {
    cloudwatch_encryption {
      cloudwatch_encryption_mode = "SSE-KMS"
      kms_key_arn                = var.kms_key_arn
    }

    job_bookmarks_encryption {
      job_bookmarks_encryption_mode = "CSE-KMS"
      kms_key_arn                   = var.kms_key_arn
    }

    s3_encryption {
      s3_encryption_mode = "SSE-KMS"
      kms_key_arn        = var.kms_key_arn
    }
  }
}

resource "aws_glue_job" "clean_trips" {
  name                   = "${var.name_prefix}-clean-trips"
  description            = "Validate raw trip CSVs and write partitioned Parquet"
  role_arn               = aws_iam_role.glue.arn
  glue_version           = "3.0"
  max_capacity           = 0.0625
  max_retries            = 1
  timeout                = 30
  security_configuration = aws_glue_security_configuration.this.name

  command {
    name            = "pythonshell"
    python_version  = "3.9"
    script_location = "s3://${var.curated_bucket}/${aws_s3_object.glue_script.key}"
  }

  default_arguments = {
    "--library-set" = "analytics"
    "--source"      = "s3://${var.raw_bucket}/trips"
    "--target"      = "s3://${var.curated_bucket}/trips"
    "--quarantine"  = "s3://${var.curated_bucket}/quarantine/trips"
  }

  execution_property {
    max_concurrent_runs = 1
  }
}

resource "aws_glue_trigger" "daily" {
  name              = "${var.name_prefix}-clean-trips-daily"
  type              = "SCHEDULED"
  schedule          = var.etl_schedule
  start_on_creation = true

  actions {
    job_name = aws_glue_job.clean_trips.name
  }
}
