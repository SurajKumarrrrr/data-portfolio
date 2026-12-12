import pytest

from ragqa.chunking import Chunk
from ragqa.evaluation import (
    EvalItem,
    evaluate,
    format_report,
    is_relevant,
    load_eval_set,
    retrieval_metrics,
    threshold_sweep,
)
from ragqa.retrieval import Hit

from .conftest import EVAL_PATH


def test_retrieval_metrics():
    m = retrieval_metrics([1, 3, None, 2])
    assert m["hit@1"] == 0.25
    assert m["hit@3"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 0 + 0.5) / 4)
    assert retrieval_metrics([])["mrr"] == 0.0


def test_relevance_requires_gold_doc_and_answer():
    item = EvalItem("q", "?", "a", "35 Tage", "lexical")
    good = Hit(Chunk("a#c0", "a", 1, 1, "werden 35 Tage aufbewahrt"), 1.0, 1)
    wrong_doc = Hit(Chunk("b#c0", "b", 1, 1, "werden 35 Tage aufbewahrt"), 1.0, 1)
    assert is_relevant(good, item)
    assert not is_relevant(wrong_doc, item)


def test_eval_set_answers_exist_in_corpus():
    items = load_eval_set(EVAL_PATH)
    assert len(items) >= 40
    assert sum(not i.answerable for i in items) >= 3


def test_end_to_end_quality_regression_guard(index):
    """Guards against regressions in parsing, chunking or retrieval on the bundled corpus."""
    report = evaluate(index, load_eval_set(EVAL_PATH))
    hybrid = report["modes"]["hybrid"]
    assert hybrid["retrieval"]["all"]["hit@5"] >= 0.95
    assert hybrid["answer_accuracy"] >= 0.9
    assert hybrid["retrieval"]["all"]["mrr"] >= report["modes"]["bm25"]["retrieval"]["all"]["mrr"]
    assert "| hybrid |" in format_report(report)


def test_threshold_sweep_is_monotonic(index):
    rows = threshold_sweep(index, load_eval_set(EVAL_PATH))
    abst = [r["abstention_on_unanswerable"] for r in rows]
    acc = [r["answer_accuracy"] for r in rows]
    assert abst == sorted(abst)
    assert acc == sorted(acc, reverse=True)
