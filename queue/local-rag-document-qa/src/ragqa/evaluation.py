"""Offline evaluation of retrieval and answer quality against a labelled question set.

Relevance is defined without hand-labelled chunk ids, so it survives re-chunking:
a chunk is relevant if it comes from the gold document AND contains the gold answer string.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragqa.answer import answer_question
from ragqa.pipeline import Index
from ragqa.retrieval import Hit
from ragqa.text import contains_answer


@dataclass(frozen=True)
class EvalItem:
    qid: str
    question: str
    doc_id: str | None
    answer: str | None
    qtype: str

    @property
    def answerable(self) -> bool:
        return self.doc_id is not None


def load_eval_set(path: Path) -> list[EvalItem]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                items.append(EvalItem(row["id"], row["question"], row["doc_id"], row["answer"], row["type"]))
    return items


def is_relevant(hit: Hit, item: EvalItem) -> bool:
    return item.answer is not None and hit.chunk.doc_id == item.doc_id and contains_answer(hit.chunk.text, item.answer)


def first_relevant_rank(hits: list[Hit], item: EvalItem) -> int | None:
    return next((h.rank for h in hits if is_relevant(h, item)), None)


def retrieval_metrics(ranks: list[int | None], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    """Hit rate@k (a.k.a. recall@k with one relevant passage) and mean reciprocal rank."""
    if not ranks:
        return {**{f"hit@{k}": 0.0 for k in ks}, "mrr": 0.0}
    out = {f"hit@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in ks}
    out["mrr"] = float(np.mean([1.0 / r if r else 0.0 for r in ranks]))
    return out


def evaluate(index: Index, items: list[EvalItem], k: int = 5, answer_k: int = 3, min_coverage: float = 0.15) -> dict:
    answerable = [i for i in items if i.answerable]
    unanswerable = [i for i in items if not i.answerable]
    report: dict = {"n_questions": len(items), "n_answerable": len(answerable), "modes": {}}

    for mode, retriever in index.retrievers.items():
        ranks: dict[str, list[int | None]] = {}
        correct, abstained_ok, latencies, failures = 0, 0, [], []
        for item in items:
            start = time.perf_counter()
            hits = retriever.search(item.question, k=k)
            ans = answer_question(item.question, retriever, index.bm25, k=answer_k, min_coverage=min_coverage)
            latencies.append((time.perf_counter() - start) * 1000)
            if not item.answerable:
                abstained_ok += ans.abstained
                continue
            rank = first_relevant_rank(hits, item)
            ranks.setdefault("all", []).append(rank)
            ranks.setdefault(item.qtype, []).append(rank)
            ok = ans.text is not None and contains_answer(ans.text, item.answer or "")
            correct += ok
            if not ok:
                failures.append({"id": item.qid, "question": item.question, "got": ans.text, "rank": rank})

        report["modes"][mode] = {
            "retrieval": {group: retrieval_metrics(r) for group, r in ranks.items()},
            "answer_accuracy": correct / len(answerable) if answerable else 0.0,
            "abstention_on_unanswerable": abstained_ok / len(unanswerable) if unanswerable else None,
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "failures": failures,
        }
    return report


SWEEP_THRESHOLDS = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3)


def threshold_sweep(
    index: Index, items: list[EvalItem], mode: str = "hybrid", thresholds: tuple[float, ...] = SWEEP_THRESHOLDS
) -> list[dict[str, float]]:
    """Trade-off between answering correctly and abstaining on out-of-scope questions.

    Answers are computed once without a threshold; each threshold then turns low-coverage
    answers into abstentions.
    """
    retriever = index.retrievers[mode]
    answers = [(item, answer_question(item.question, retriever, index.bm25, min_coverage=0.0)) for item in items]
    answerable = [(i, a) for i, a in answers if i.answerable]
    unanswerable = [(i, a) for i, a in answers if not i.answerable]
    rows = []
    for t in thresholds:
        correct = sum(a.coverage >= t and contains_answer(a.text or "", i.answer or "") for i, a in answerable)
        abstained = sum(a.coverage < t for _, a in unanswerable)
        rows.append(
            {
                "threshold": t,
                "answer_accuracy": correct / len(answerable) if answerable else 0.0,
                "abstention_on_unanswerable": abstained / len(unanswerable) if unanswerable else 0.0,
            }
        )
    return rows


def format_sweep(rows: list[dict[str, float]]) -> str:
    lines = ["| min_coverage | Answer acc. (answerable) | Abstain (unanswerable) |", "|---|---|---|"]
    lines += [
        f"| {r['threshold']:.2f} | {r['answer_accuracy']:.3f} | {r['abstention_on_unanswerable']:.2f} |" for r in rows
    ]
    return "\n".join(lines)


def format_report(report: dict) -> str:
    """Render the evaluation dict as a Markdown table."""
    lines = [
        f"Questions: {report['n_questions']} ({report['n_answerable']} answerable)",
        "",
        "| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@1 lexical | Hit@1 paraphrase "
        "| Answer acc. | Abstain (unanswerable) | p50 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, m in report["modes"].items():
        r = m["retrieval"]
        abst = m["abstention_on_unanswerable"]
        lines.append(
            f"| {mode} | {r['all']['hit@1']:.3f} | {r['all']['hit@3']:.3f} | {r['all']['hit@5']:.3f} "
            f"| {r['all']['mrr']:.3f} | {r.get('lexical', {}).get('hit@1', 0):.3f} "
            f"| {r.get('paraphrase', {}).get('hit@1', 0):.3f} | {m['answer_accuracy']:.3f} "
            f"| {'-' if abst is None else f'{abst:.2f}'} | {m['p50_latency_ms']:.1f} |"
        )
    return "\n".join(lines)
