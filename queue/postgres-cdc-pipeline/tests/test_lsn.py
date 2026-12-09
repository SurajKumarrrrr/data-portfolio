import pytest

from cdc.lsn import int_to_lsn, lsn_to_int


@pytest.mark.parametrize(
    ("text", "value"),
    [("0/0", 0), ("0/16B3748", 0x16B3748), ("16/B374D848", (0x16 << 32) | 0xB374D848)],
)
def test_round_trip(text: str, value: int) -> None:
    assert lsn_to_int(text) == value
    assert int_to_lsn(value) == text


def test_ordering_matches_wal_order() -> None:
    assert lsn_to_int("1/0") > lsn_to_int("0/FFFFFFFF")


@pytest.mark.parametrize("bad", ["", "123", "0/xyz", "0/100000000"])
def test_invalid_text(bad: str) -> None:
    with pytest.raises(ValueError):
        lsn_to_int(bad)


def test_out_of_range_int() -> None:
    with pytest.raises(ValueError):
        int_to_lsn(-1)
