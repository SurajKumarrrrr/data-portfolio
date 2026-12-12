# local-rag-document-qa

Question answering over German PDF documents that runs fully offline: PDF parsing, German-aware chunking, BM25 + local embeddings with hybrid fusion, cited extractive answers, and a labelled evaluation set that measures all of it.

![CI](https://github.com/SurajKumarrrrr/local-rag-document-qa/actions/workflows/ci.yml/badge.svg)

> **Data note:** the six documents are **fictional internal policies** of a made-up company ("Mainblick Analytics GmbH"), written for this project and rendered to PDF by the code. They are not real rules of any organisation. The 44 evaluation questions were written by the same author as the documents, so the scores below are optimistic compared with real user questions on a real document collection.

## Problem

Companies in Germany keep a lot of knowledge in PDFs: HR policies, runbooks, compliance rules. Employees ask simple questions ("Wie lange werden Backups aufbewahrt?") and the answer is buried on page 2 of some document. A retrieval-augmented system can answer those questions, but in practice three things decide whether it is usable:

1. **Ingestion quality**: PDF text extraction, sentence boundaries and page breaks.
2. **Retrieval quality on German**: umlaut spellings (`ü` vs `ue`), compounds (`Urlaubstage` vs `Urlaubsanspruch`) and paraphrases.
3. **Measurement**: without a labelled evaluation set every change is guesswork.

The constraint here: no cloud APIs and no model downloads. Documents can be confidential, and the pipeline should run on a laptop or in CI.

## Approach

```mermaid
flowchart LR
    MD[Markdown corpus<br/>data/corpus] -->|fpdf2| PDF[PDFs]
    PDF -->|pypdf + cleaning| PG[Pages]
    PG -->|sentence split, page-aware| CH[Chunks<br/>~70 words, 1-sentence overlap]
    CH --> BM[BM25<br/>stemmed, umlaut-folded tokens]
    CH --> DE[Dense: char 3-5-gram TF-IDF<br/>→ SVD/LSA embeddings]
    BM --> RRF[Hybrid<br/>reciprocal rank fusion]
    DE --> RRF
    RRF --> ANS[Extractive answer<br/>best sentence + citation<br/>or abstain]
    Q[Question] --> BM & DE
    EVAL[44 labelled questions] -.-> M[Hit@k, MRR,<br/>answer accuracy,<br/>abstention]
    ANS -.-> M
```

- **Ingestion** (`pdfs.py`): pypdf extracts text per page; the cleaner rejoins words hyphenated across line breaks but keeps German coordination hyphens (`An- und Abreisetage`).
- **Chunking** (`chunking.py`): a sentence splitter that does not break on German ordinals (`31. Maerz`, `2. Klasse`) but does break before numbered section headings. Chunks are built per document, not per page, so a sentence that crosses a page break stays whole. Each chunk keeps its page range for citations.
- **Lexical retrieval** (`retrieval.py`): BM25 written from scratch on top of a German normaliser (umlaut folding, stopwords, light suffix stemming).
- **Dense retrieval**: "local embeddings" learned from the corpus itself. Character n-gram TF-IDF goes through truncated SVD (latent semantic analysis), then cosine similarity is computed on L2-normalised vectors. Character n-grams pick up the parts that German compounds share. No download is needed, and the `Retriever` protocol makes it easy to swap in a sentence-transformer later.
- **Hybrid**: reciprocal rank fusion (`1 / (60 + rank)`). It uses ranks only, so unbounded BM25 scores and cosine similarities need no calibration against each other.
- **Answering** (`answer.py`): from the top 3 chunks, return the sentence that covers the largest share of the question's IDF mass, quoted word for word with `document.pdf, S. n`. If coverage is below a threshold the system says it found no answer. Nothing is generated, so nothing can be hallucinated.
- **Evaluation** (`evaluation.py`): a chunk counts as relevant if it comes from the gold document **and** contains the gold answer string. The labels therefore survive any change to chunk size. The 40 answerable questions are tagged `lexical` (25) or `paraphrase` (15), and 4 out-of-scope questions test abstention.

## Results

Output of `make evaluate` on the bundled synthetic corpus (6 PDFs, 7 pages, 34 chunks, dense dimension 33):

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@1 lexical | Hit@1 paraphrase | Answer acc. | Abstain (unanswerable) | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.925 | 1.000 | 1.000 | 0.958 | 0.960 | 0.867 | 0.900 | 0.50 | 0.3 ms |
| Dense (LSA) | 0.975 | 1.000 | 1.000 | 0.988 | 1.000 | 0.933 | 0.975 | 0.50 | 2.1 ms |
| **Hybrid (RRF)** | **1.000** | 1.000 | 1.000 | **1.000** | 1.000 | 1.000 | **0.975** | 0.50 | 2.2 ms |

Abstention threshold sweep (hybrid). This is the trade-off between answering and saying "no answer":

| min_coverage | Answer accuracy (40 answerable) | Abstention (4 unanswerable) |
|---|---|---|
| 0.00 | 0.975 | 0.00 |
| 0.10 | 0.975 | 0.50 |
| **0.15 (default)** | 0.975 | 0.50 |
| 0.20 | 0.950 | 0.75 |
| 0.25 | 0.875 | 1.00 |
| 0.30 | 0.800 | 1.00 |

What the numbers show (on this small, synthetic set):

- BM25 is weakest on paraphrases (0.867 Hit@1). Its misses were vocabulary gaps: *Nachweis* vs *Immatrikulationsbescheinigung*, *Nummer anrufen* vs *Rufnummer melden*. Character n-gram embeddings closed most of them, and hybrid fusion put the right chunk at rank 1 for all 40 questions.
- The one answer every mode gets wrong: "Wann darf ich in der **ersten** Klasse fahren?" The document says "**1.** Klasse". Neither word tokens nor character n-grams link a written-out ordinal to a digit. A real semantic embedding model or query normalisation would be needed.
- Abstention is the weak point. IDF coverage can't fully separate "answerable with different words" from "not in the documents". Catching all 4 out-of-scope questions would cost 4 to 7 correct answers (0.25 to 0.30), so the default keeps recall high. The threshold was chosen on this same small set, and there is no held-out split.
- Two bugs were found by the evaluation, not by unit tests. Chunking per page cut the fact "fuenf Tage Bildungsurlaub" in half at the page break. Section headings were glued onto the previous sentence. Both fixes are now covered by tests.

Example:

```text
$ python -m ragqa ask "Wie lange werden die täglichen Backups aufbewahrt?"
Antwort: Die Sicherungen werden 35 Tage aufbewahrt.
Quelle:  datenplattform_betrieb.pdf, S. 1 (coverage=0.26)

$ python -m ragqa ask "Gibt es eine Kantine mit vegetarischem Essen?"
Keine Antwort in den Dokumenten gefunden (coverage=0.00).
```

## How to run

```bash
make install     # pip install -r requirements-dev.txt
make test        # 37 pytest tests, no network needed
make run         # render PDFs -> build index -> evaluate -> ask a sample question

# or step by step
export PYTHONPATH=src
python -m ragqa build-pdfs
python -m ragqa index
python -m ragqa evaluate                       # writes artifacts/eval_report.{md,json}
python -m ragqa ask "Wann ist die Kernarbeitszeit?" --mode hybrid --show-context
```

To use your own documents, put PDFs in `data/pdfs/` (or pass `--pdfs DIR`) and run `index` and `ask`. The evaluation set only fits the bundled corpus.

## Project structure

```text
├── data/
│   ├── corpus/            # 6 fictional German policy documents (Markdown source of the PDFs)
│   └── eval/questions.jsonl  # 40 answerable + 4 unanswerable labelled questions
├── src/ragqa/
│   ├── text.py            # normalisation, stopwords, stemming, sentence splitting
│   ├── pdfs.py            # Markdown -> PDF rendering, PDF -> cleaned page text
│   ├── chunking.py        # page-aware, sentence-based chunking with overlap
│   ├── retrieval.py       # BM25, LSA dense retriever, RRF hybrid
│   ├── answer.py          # extractive answer selection + abstention
│   ├── pipeline.py        # build / save / load the index
│   ├── evaluation.py      # Hit@k, MRR, answer accuracy, threshold sweep
│   └── cli.py             # build-pdfs | index | ask | evaluate
├── tests/                 # unit tests + end-to-end quality regression guard
├── Makefile
└── .github/workflows/ci.yml   # ruff + pytest + full evaluation on every push
```

## What I'd do next

- Swap the LSA encoder for a multilingual sentence-transformer (e.g. `multilingual-e5-small`) through the same `Retriever` interface, and rerun the evaluation to see whether it fixes the ordinal paraphrase case and separates out-of-scope questions better.
- Add a cross-encoder reranker on the top 10 hits, and an optional local LLM (e.g. via Ollama) that writes a fluent answer from the retrieved chunks. Measure its faithfulness against the extractive baseline.
- Build a larger evaluation set with questions written by people who never saw the documents, and split it into tuning and test sets for the abstention threshold.
- Handle real-world PDFs: scanned pages (OCR), tables and multi-column layouts.

## Interview notes

- **Why measure before adding models:** the evaluation set found two ingestion bugs (a page-break split and merged headings) that no model choice would have fixed. In RAG, retrieval and chunking errors usually cost more than the generator.
- **Why hybrid with RRF:** BM25 is precise on exact terms like `4444` or `99,5 Prozent`, and embeddings handle paraphrases. RRF combines them using ranks only, so there is no score normalisation to tune. Here it went from 0.925 (BM25) to 1.000 Hit@1.
- **German-specific choices:** umlaut folding so `Führungskraft` matches `Fuehrungskraft`, a sentence splitter that respects ordinals, and character n-grams for compounds. Off-the-shelf English defaults get each of these wrong.
- **Label design:** relevance = gold document plus gold answer string, not hard-coded chunk ids. I could change chunk size or overlap without relabelling anything.
- **Abstention is a product decision:** the threshold sweep makes the trade-off explicit (catching every out-of-scope question costs 4 to 7 correct answers). That conversation should happen with stakeholders, not be hidden in a constant.
