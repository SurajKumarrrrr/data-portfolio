import json

from lakehouse.generate import GeneratorConfig, generate_batches, write_batches


def test_generator_is_deterministic():
    cfg = GeneratorConfig(days=3, new_orders_per_day=50)
    assert generate_batches(cfg) == generate_batches(cfg)


def test_different_seed_changes_output():
    a = generate_batches(GeneratorConfig(days=2, new_orders_per_day=50, seed=1))
    b = generate_batches(GeneratorConfig(days=2, new_orders_per_day=50, seed=2))
    assert a != b


def test_schema_change_appears_on_configured_day():
    cfg = GeneratorConfig(days=3, new_orders_per_day=60, schema_change_day=3,
                          malformed_rate=0.0)
    batches = list(generate_batches(cfg).values())
    day1 = [json.loads(line) for line in batches[0]]
    day3 = [json.loads(line) for line in batches[2]]
    assert not any("coupon_code" in e for e in day1)
    assert all("coupon_code" in e for e in day3 if e["order_ts"].startswith("2026-11-03"))


def test_write_batches_names_files_by_date(tmp_path):
    paths = write_batches(generate_batches(GeneratorConfig(days=2, new_orders_per_day=10)),
                          tmp_path)
    assert [p.name for p in paths] == ["orders_2026-11-01.jsonl", "orders_2026-11-02.jsonl"]
