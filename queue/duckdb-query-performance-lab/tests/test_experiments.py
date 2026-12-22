from perflab.experiments import OPTIMIZER_ABLATIONS, PLAN_ONLY_ABLATION


def _q(results, query, layout):
    return next(
        r for r in results["pruning"]["queries"] if r["query"] == query and r["layout"] == layout
    )


def test_all_layouts_return_identical_answers(lab_results):
    assert all(lab_results["pruning"]["results_identical"].values())


def test_hive_partition_query_skips_files(lab_results):
    r = _q(lab_results, "month_by_partition", "hive_year_month")
    assert r["files_scanned"] == 1
    assert r["files_total"] == 24


def test_customer_sorted_layout_reads_fewest_row_groups_for_customer_query(lab_results):
    by_customer = _q(lab_results, "one_customer", "flat_sorted_customer")
    by_date = _q(lab_results, "one_customer", "flat_sorted_date")
    assert by_customer["row_groups_scanned"] <= by_date["row_groups_scanned"]


def test_row_group_sweep_monotonic_in_group_count(lab_results):
    counts = [r["row_groups"] for r in lab_results["row_groups"]]
    assert counts == sorted(counts, reverse=True)


def test_codecs_compress(lab_results):
    sizes = {r["codec"]: r["size_mb"] for r in lab_results["codecs"]}
    assert sizes["zstd"] < sizes["uncompressed"]


def test_optimizer_ablation(lab_results):
    opt = lab_results["optimizer"]
    assert opt["results_identical"]
    runs = {r["config"]: r for r in opt["runs"]}
    assert set(runs) == set(OPTIMIZER_ABLATIONS)
    assert runs["no_filter_pushdown"]["rows_scanned"] > runs["default"]["rows_scanned"]
    assert (
        runs["no_join_filter_pushdown+no_join_order"]["join_output_rows"]
        >= runs["no_join_filter_pushdown"]["join_output_rows"]
    )
    assert opt["plan_only"]["config"] == PLAN_ONLY_ABLATION[0]
    assert opt["plan_only"]["has_cross_product"]


def test_meta_is_recorded(lab_results):
    m = lab_results["meta"]
    assert m["rows"] == 60_000
    assert m["seed"] == 7
    assert m["duckdb"]
