import pandas as pd

from datavault.generate import SourceSimulator
from datavault.pipeline import main, run


def test_simulator_is_deterministic():
    a = SourceSimulator(seed=7).batches(3)
    b = SourceSimulator(seed=7).batches(3)
    for x, y in zip(a, b, strict=True):
        for name in x.extracts():
            pd.testing.assert_frame_equal(x.extracts()[name], y.extracts()[name])


def test_simulator_produces_realistic_noise():
    batches = SourceSimulator(seed=1).batches(4)
    assert len(batches[0].crm_customers) == 200
    later = pd.concat([b.crm_customers for b in batches[1:]])
    assert later["customer_id"].str.startswith(" ").any()  # messy keys
    assert later.duplicated().any()  # exact duplicate rows
    shop = pd.concat([b.shop_orders for b in batches])
    assert shop["customer_id"].isna().any()  # guest checkouts
    assert set(shop["status"]) <= {"placed", "shipped", "delivered", "cancelled"}
    assert {"shipped", "delivered"} <= set(shop["status"])


def test_order_status_never_goes_backwards():
    rank = {"placed": 0, "shipped": 1, "delivered": 2, "cancelled": 2}
    seen: dict[str, int] = {}
    for batch in SourceSimulator(seed=3).batches(6):
        for order_id, status in batch.shop_orders[["order_id", "status"]].drop_duplicates().values:
            assert rank[status] >= seen.get(order_id, 0)
            seen[order_id] = rank[status]


def test_pipeline_end_to_end(tmp_path):
    metrics = run(days=4, seed=11, db_path=str(tmp_path / "v.duckdb"), out_dir=str(tmp_path))
    assert metrics["replay_inserted"] == 0
    assert all(c.passed for c in metrics["checks"])
    assert metrics["counts"]["mart_order_lines"] == metrics["counts"]["link_order_product"]
    assert "Integrity checks passed" in (tmp_path / "summary.md").read_text()


def test_cli_exits_cleanly(tmp_path, capsys):
    main(["--days", "2", "--db", str(tmp_path / "v.duckdb"), "--out", str(tmp_path / "r")])
    assert "Data Vault load summary" in capsys.readouterr().out
