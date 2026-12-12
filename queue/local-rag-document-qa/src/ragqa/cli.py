"""Command line interface: ``python -m ragqa {build-pdfs,index,ask,evaluate}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragqa.answer import answer_question
from ragqa.evaluation import evaluate, format_report, format_sweep, load_eval_set, threshold_sweep
from ragqa.pdfs import build_corpus_pdfs
from ragqa.pipeline import build_index, load_index, save_index

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / "corpus"
PDF_DIR = ROOT / "data" / "pdfs"
EVAL_PATH = ROOT / "data" / "eval" / "questions.jsonl"
INDEX_PATH = ROOT / "artifacts" / "index.pkl"
REPORT_DIR = ROOT / "artifacts"


def _cmd_build_pdfs(args: argparse.Namespace) -> None:
    paths = build_corpus_pdfs(args.corpus, args.pdfs)
    print(f"Rendered {len(paths)} PDFs to {args.pdfs}")


def _cmd_index(args: argparse.Namespace) -> None:
    index = build_index(args.pdfs, max_words=args.max_words)
    save_index(index, args.index)
    dense = index.retrievers["dense"]
    print(
        f"Indexed {index.n_docs} documents, {index.n_pages} pages, {len(index.chunks)} chunks "
        f"(dense dim={getattr(dense, 'dim', '?')}) -> {args.index}"
    )


def _cmd_ask(args: argparse.Namespace) -> None:
    index = load_index(args.index)
    ans = answer_question(args.question, index.retrievers[args.mode], index.bm25, k=args.k)
    if ans.abstained:
        print(f"Keine Antwort in den Dokumenten gefunden (coverage={ans.coverage:.2f}).")
    else:
        print(f"Antwort: {ans.text}\nQuelle:  {ans.citation} (coverage={ans.coverage:.2f})")
    if args.show_context:
        for hit in ans.contexts:
            print(f"\n[{hit.rank}] {hit.chunk.chunk_id} score={hit.score:.3f}\n    {hit.chunk.text}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    index = load_index(args.index)
    items = load_eval_set(args.eval)
    report = evaluate(index, items, min_coverage=args.min_coverage)
    report["threshold_sweep_hybrid"] = threshold_sweep(index, items)
    table = (
        format_report(report)
        + "\n\nAbstention threshold sweep (hybrid):\n\n"
        + format_sweep(report["threshold_sweep_hybrid"])
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORT_DIR / "eval_report.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    for mode, metrics in report["modes"].items():
        for failure in metrics["failures"]:
            print(f"  [{mode}] miss {failure['id']}: {failure['question']} -> {failure['got']!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragqa", description="Offline Q&A over German PDF documents")
    parser.add_argument("--pdfs", type=Path, default=PDF_DIR)
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-pdfs", help="render the bundled Markdown corpus to PDFs")
    p.add_argument("--corpus", type=Path, default=CORPUS_DIR)
    p.set_defaults(func=_cmd_build_pdfs)

    p = sub.add_parser("index", help="parse PDFs, chunk and build all retrievers")
    p.add_argument("--max-words", type=int, default=70)
    p.set_defaults(func=_cmd_index)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--show-context", action="store_true")
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("evaluate", help="run the labelled evaluation set")
    p.add_argument("--eval", type=Path, default=EVAL_PATH)
    p.add_argument("--min-coverage", type=float, default=0.15)
    p.set_defaults(func=_cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
