from scd2.generator import ChangeRates, generate_snapshots, write_snapshots


def test_generator_is_deterministic():
    a = generate_snapshots(200, 5, seed=7)
    b = generate_snapshots(200, 5, seed=7)
    c = generate_snapshots(200, 5, seed=8)
    assert all(x[1].equals(y[1]) for x, y in zip(a, b, strict=True))
    assert not a[-1][1].equals(c[-1][1])


def test_snapshots_have_unique_keys_and_consecutive_dates():
    snaps = generate_snapshots(300, 10)
    dates = [d for d, _ in snaps]
    assert all((b - a).days == 1 for a, b in zip(dates, dates[1:], strict=False))
    for _, df in snaps:
        assert df["customer_id"].is_unique
        assert list(df.columns) == ["customer_id", "name", "email", "city", "segment"]


def test_new_customers_are_added_every_day():
    snaps = generate_snapshots(100, 4, rates=ChangeRates(delete=0.0, new_per_day=5))
    assert [len(df) for _, df in snaps] == [100, 105, 110, 115]


def test_write_snapshots(tmp_path):
    paths = write_snapshots(generate_snapshots(10, 2), tmp_path)
    assert [p.name for p in paths] == ["customers_2026-01-01.csv", "customers_2026-01-02.csv"]
    assert paths[0].read_text().startswith("customer_id,name,email,city,segment")
