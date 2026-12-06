from dataprof.report import human_bytes, svg_bars


def test_human_bytes():
    assert human_bytes(512) == "512 B"
    assert human_bytes(2048) == "2.0 KB"
    assert human_bytes(5 * 1024**2) == "5.0 MB"


def test_svg_bars_escapes_labels():
    svg = str(svg_bars([{"label": "<b>", "count": 3}, {"label": "x", "count": 0}]))
    assert svg.count("<rect") == 2
    assert "&lt;b&gt;" in svg


def test_svg_bars_empty():
    assert str(svg_bars([])) == ""
