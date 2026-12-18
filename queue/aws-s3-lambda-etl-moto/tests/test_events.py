from s3etl.events import make_s3_event, parse_s3_event


def test_round_trip_decodes_url_encoded_key():
    key = "incoming/orders/2026-12-03/ST007 manual upload.csv"
    event = make_s3_event("raw", key, size=10, etag='"abc"')
    assert "+" in event["Records"][0]["s3"]["object"]["key"]
    objects, skipped = parse_s3_event(event, prefix="incoming/orders/")
    assert skipped == []
    assert objects[0].key == key
    assert objects[0].etag == "abc"
    assert objects[0].stem == "ST007 manual upload"


def test_format_and_compression_detection():
    objs, _ = parse_s3_event(make_s3_event("raw", "incoming/orders/a/ST1_x.jsonl.gz"))
    assert objs[0].is_gzip and objs[0].fmt == "jsonl" and objs[0].stem == "ST1_x"


def test_skips_wrong_prefix_suffix_and_event_type():
    e1 = make_s3_event("raw", "other/file.csv")
    e2 = make_s3_event("raw", "incoming/orders/readme.txt")
    e3 = make_s3_event("raw", "incoming/orders/x.csv")
    e3["Records"][0]["eventName"] = "ObjectRemoved:Delete"
    event = {"Records": e1["Records"] + e2["Records"] + e3["Records"]}
    objects, skipped = parse_s3_event(event, prefix="incoming/orders/")
    assert objects == []
    assert len(skipped) == 3


def test_ignores_non_s3_records():
    assert parse_s3_event({"Records": [{"eventSource": "aws:sqs"}]}) == ([], [])
