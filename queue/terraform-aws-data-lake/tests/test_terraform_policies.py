"""Policy-as-code checks on the Terraform source.

These run in milliseconds without Terraform or AWS credentials and encode the
team rules a reviewer would otherwise check by hand. Checkov/tflint in CI add
the broad, generic rule sets on top.
"""

from __future__ import annotations

import pytest

from tests.tf_utils import TF_DIR, attr, blocks, named_blocks, resources

S3_COMPANIONS = [
    "aws_s3_bucket_public_access_block",
    "aws_s3_bucket_versioning",
    "aws_s3_bucket_ownership_controls",
    "aws_s3_bucket_lifecycle_configuration",
    "aws_s3_bucket_policy",
]


def test_terraform_files_parse():
    files = list(TF_DIR.rglob("*.tf"))
    assert len(files) >= 10
    assert resources("aws_s3_bucket"), "expected at least one bucket"


@pytest.mark.parametrize("companion", S3_COMPANIONS)
def test_every_bucket_has_hardening_companion(companion):
    """Each bucket resource must be covered by the same for_each in every companion."""
    buckets = resources("aws_s3_bucket")
    companions = resources(companion)
    assert companions, f"missing {companion}"
    bucket_sets = {attr(b, "for_each") for b in buckets}
    assert bucket_sets <= {attr(c, "for_each") for c in companions}


def test_public_access_fully_blocked():
    for pab in resources("aws_s3_bucket_public_access_block"):
        flags = ("block_public_acls", "block_public_policy", "ignore_public_acls", "restrict_public_buckets")
        for flag in flags:
            assert attr(pab, flag) is True, flag


def test_versioning_enabled():
    for v in resources("aws_s3_bucket_versioning"):
        assert attr(attr(v, "versioning_configuration"), "status") == "Enabled"


def test_buckets_use_kms_except_log_bucket():
    sse = {attr(b, "bucket"): b for b in resources("aws_s3_bucket_server_side_encryption_configuration")}
    kms = [b for b in sse.values() if attr(b, "for_each") == "${local.kms_buckets}"]
    assert len(kms) == 1
    default = attr(attr(kms[0], "rule"), "apply_server_side_encryption_by_default")
    assert attr(default, "sse_algorithm") == "aws:kms"
    assert "var.kms_key_arn" in attr(default, "kms_master_key_id")
    assert '${aws_s3_bucket.this["logs"].id}' in sse  # log bucket has its own SSE-S3 config
    # Only the access-log bucket may opt out of KMS (S3 logging cannot target SSE-KMS).
    (local_block,) = [doc for _, _, doc in _locals_with("buckets")]
    non_kms = [name for name, cfg in attr(local_block, "buckets").items() if cfg["kms"] is False]
    assert non_kms == ["logs"]
    assert "if v.kms" in attr(local_block, "kms_buckets")


def test_tls_enforced_in_bucket_policy():
    docs = [body for _, t, n, body in blocks("data") if t == "aws_iam_policy_document" and n == "bucket"]
    assert docs
    deny = [s for s in docs[0]["statement"] if attr(s, "effect") == "Deny"]
    assert any(attr(attr(s, "condition"), "variable") == "aws:SecureTransport" for s in deny)


def test_kms_key_rotation():
    for key in resources("aws_kms_key"):
        assert attr(key, "enable_key_rotation") is True
        assert attr(key, "deletion_window_in_days") >= 7


def test_athena_workgroup_enforces_encryption_and_scan_limit():
    (wg,) = resources("aws_athena_workgroup")
    config = attr(wg, "configuration")
    assert attr(config, "enforce_workgroup_configuration") is True
    assert "bytes_scanned_cutoff_per_query" in config
    enc = attr(attr(config, "result_configuration"), "encryption_configuration")
    assert attr(enc, "encryption_option") == "SSE_KMS"


def test_glue_job_uses_security_configuration():
    (job,) = resources("aws_glue_job")
    assert "aws_glue_security_configuration" in attr(job, "security_configuration")
    (sec,) = resources("aws_glue_security_configuration")
    enc = attr(sec, "encryption_configuration")
    assert attr(attr(enc, "s3_encryption"), "s3_encryption_mode") == "SSE-KMS"
    assert attr(attr(enc, "cloudwatch_encryption"), "cloudwatch_encryption_mode") == "SSE-KMS"


def test_glue_catalog_encrypted():
    (settings,) = resources("aws_glue_data_catalog_encryption_settings")
    inner = attr(settings, "data_catalog_encryption_settings")
    assert attr(attr(inner, "encryption_at_rest"), "catalog_encryption_mode") == "SSE-KMS"


def test_curated_table_uses_partition_projection():
    tables = {attr(t, "name"): t for t in resources("aws_glue_catalog_table")}
    params = attr(tables["trips"], "parameters")
    assert params["projection.enabled"] == "true"
    assert "$${dt}" in params["storage.location.template"]


def test_glue_role_is_least_privilege():
    """No wildcard actions and no wildcard resources in Allow statements of the Glue role."""
    (doc,) = [body for _, t, n, body in blocks("data") if t == "aws_iam_policy_document" and n == "glue"]
    for stmt in doc["statement"]:
        actions = attr(stmt, "actions")
        resources_ = attr(stmt, "resources")
        assert all(a != "*" and not a.endswith(":*") for a in actions), stmt
        assert "*" not in resources_, stmt


def test_all_variables_typed_and_documented():
    found = list(named_blocks("variable"))
    assert len(found) >= 15
    for path, name, body in found:
        assert attr(body, "description"), f"{path.name}:{name} lacks a description"
        assert attr(body, "type"), f"{path.name}:{name} lacks a type"


def test_all_outputs_documented():
    for path, name, body in named_blocks("output"):
        assert attr(body, "description"), f"{path.name}:{name} lacks a description"


def test_provider_version_pinned():
    (versions,) = [doc for p, doc in _docs() if p.name == "versions.tf" and p.parent == TF_DIR]
    tf = attr(versions, "terraform")
    aws = attr(attr(tf, "required_providers"), "aws")
    assert aws["version"].startswith("~>")
    assert attr(tf, "required_version")


def _docs():
    from tests.tf_utils import load_all

    return load_all().items()


def _locals_with(key):
    for path, doc in _docs():
        for block in doc.get("locals", []):
            if key in block:
                yield path, key, block
