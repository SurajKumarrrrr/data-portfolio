import pytest

from dataprof.alerts import Alert, evaluate, filter_alerts, parse_ignore, worst_severity
from dataprof.io import load_table
from dataprof.profile import profile_table
from dataprof.synthetic import INJECTED_ISSUES


def warning_or_worse(path, ignore=None):
    alerts = filter_alerts(evaluate(profile_table(load_table(path))), ignore)
    return {(a.column, a.rule) for a in alerts if a.severity in {"warning", "error"}}


def test_all_injected_issues_are_found(messy_csv):
    found = warning_or_worse(messy_csv)
    assert INJECTED_ISSUES.issubset(found)


def test_only_known_extra_alert_is_optional_review_text(messy_csv):
    found = warning_or_worse(messy_csv)
    assert found - INJECTED_ISSUES == {("review_text", "missing")}


def test_clean_data_has_no_warnings_after_accepting_optional_field(clean_csv):
    assert warning_or_worse(clean_csv, ignore=["missing:review_text"]) == set()


def test_alerts_sorted_by_severity(messy_csv):
    alerts = evaluate(profile_table(load_table(messy_csv)))
    assert alerts[0].severity == "error"
    assert alerts[-1].severity == "info"


def test_parse_ignore():
    assert parse_ignore("missing") == ("missing", None)
    assert parse_ignore("missing:email") == ("missing", "email")
    with pytest.raises(ValueError):
        parse_ignore(":email")


def test_filter_alerts_by_rule_and_column():
    alerts = [
        Alert("warning", "missing", "a", ""),
        Alert("warning", "missing", "b", ""),
        Alert("info", "skewed", "a", ""),
    ]
    assert len(filter_alerts(alerts, ["missing"])) == 1
    assert len(filter_alerts(alerts, ["missing:a"])) == 2
    assert filter_alerts(alerts, None) == alerts


def test_worst_severity():
    assert worst_severity([]) is None
    assert worst_severity([Alert("info", "x", None, ""), Alert("error", "y", None, "")]) == "error"
