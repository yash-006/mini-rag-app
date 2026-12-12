"""
Evaluate retrieval quality and measure latency.

  python -m scripts.run_eval             retrieval + rerank only (no LLM calls)
  python -m scripts.run_eval --generate  also generate and check answers
  python -m scripts.run_eval --rescore   re-score cached results, no API calls
  python -m scripts.run_eval --check-labels   write a label review, no API calls

All runs use a separate Qdrant collection (mini_rag_eval), never the app's.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from qdrant_client import models

from scripts.eval_ingest import RateLimiter, throttled_embeddings, verify_ingestion
from src import generator, retriever, vector_store
from src.clients import get_qdrant_client
from src.document_loader import extract_text
from src.embeddings import EMBEDDING_DIMENSION, MODEL_NAME as EMBEDDING_MODEL
from src.eval_utils import (
    MIN_EVIDENCE_COVERAGE,
    chunk_spans,
    covered_evidence,
    evidence_spans,
    is_no_answer,
    keywords_present,
    mean,
    normalise,
    percentile,
    ranking_metrics,
)
from src.metrics import estimate_cost
from src.reranker import MIN_RELEVANCE_SCORE, MODEL_NAME as RERANK_MODEL, rerank_chunks
from src.text_chunker import chunk_text
from src.vector_store import delete_document, make_document_id, store_chunks

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation"
EVAL_COLLECTION = "mini_rag_eval"

# Keep these the same as in app.py
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
TOP_N = 3

# Vector order and reranked order are compared at the same K values.
KS = (1, 3, 5)
# The production view only ever keeps TOP_N chunks.
PRODUCTION_KS = (1, 3)

STAGES = (
    "embedding_s",
    "search_s",
    "rerank_s",
    "retrieval_total_s",
    "generation_s",
    "end_to_end_s",
)


@contextmanager
def evaluation_collection(name: str):
    """Point the app's storage and search code at the evaluation collection."""

    if name == vector_store.COLLECTION_NAME:
        raise ValueError("Evaluation must not use the app's collection.")

    originals = (vector_store.COLLECTION_NAME, retriever.COLLECTION_NAME)
    vector_store.COLLECTION_NAME = retriever.COLLECTION_NAME = name

    try:
        yield
    finally:
        vector_store.COLLECTION_NAME, retriever.COLLECTION_NAME = originals


def ensure_collection(name: str) -> None:
    client = get_qdrant_client()

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSION, distance=models.Distance.COSINE
            ),
        )


class LocalFile:
    """Lets the app's own extract_text() read a file from disk."""

    def __init__(self, path: Path):
        self.name = path.name
        self._path = path

    def getvalue(self) -> bytes:
        return self._path.read_bytes()


def load_document_text(path: Path) -> str:
    """
    Read a document for evaluation with the same line endings on every OS,
    so chunks, evidence positions and the cache fingerprint are identical.
    """

    return extract_text(LocalFile(path)).replace("\r\n", "\n")


# ---------------- TIMING (wraps the app code, does not change it) ----------------

@contextmanager
def capture_embedding_time(timings: dict):
    original = retriever.generate_embedding

    def timed(*args, **kwargs):
        start = time.perf_counter()
        result = original(*args, **kwargs)
        timings["embedding_s"] = time.perf_counter() - start
        return result

    retriever.generate_embedding = timed

    try:
        yield
    finally:
        retriever.generate_embedding = original


@contextmanager
def capture_model_info(info: dict):
    """Record which model answered (primary or backup) and thinking tokens."""

    original = generator._generate_with_retry

    def recorded(prompt):
        response = original(prompt)
        usage = getattr(response, "usage_metadata", None)
        info["model"] = getattr(response, "model_version", None) or "unknown"
        info["thought_tokens"] = getattr(usage, "thoughts_token_count", 0) or 0
        return response

    generator._generate_with_retry = recorded

    try:
        yield
    finally:
        generator._generate_with_retry = original


def live_retrieval(question: str, document_id: str, timings: dict) -> list[dict]:
    start = time.perf_counter()

    with capture_embedding_time(timings):
        retrieved = retriever.retrieve_chunks(
            query=question, top_k=TOP_K, document_id=document_id
        )

    total = time.perf_counter() - start
    # Everything in retrieval that is not embedding is the vector search.
    timings["search_s"] = total - timings.get("embedding_s", 0.0)

    return retrieved


def live_rerank(question: str, retrieved: list[dict], timings: dict) -> list[dict]:
    """Rerank ALL candidates, unfiltered, in one call."""

    start = time.perf_counter()
    reranked = rerank_chunks(
        query=question,
        retrieved_chunks=retrieved,
        top_n=len(retrieved),
        min_score=0.0,
    )
    timings["rerank_s"] = time.perf_counter() - start

    return reranked


def production_view(reranked: list[dict]) -> list[dict]:
    """The chunks the app would keep: score cutoff, then the first TOP_N."""

    return [
        chunk for chunk in reranked
        if chunk["rerank_score"] >= MIN_RELEVANCE_SCORE
    ][:TOP_N]


# ---------------- ONE QUESTION ----------------

def evaluate_question(
    item: dict,
    document_id: str,
    text: str,
    chunks: list[str],
    spans: list[tuple[int, int]],
    cached: dict | None = None,
    rescore: bool = False,
    generate: bool = False,
) -> tuple[dict, dict | None]:
    """
    Return (result, cache entry). Never raises for a failed question:
    the failing stage and error are recorded in the result instead.
    """

    question = item["question"]
    expect_no_answer = item.get("expect_no_answer", False)
    result = {
        "question": question,
        "category": item.get("category", "uncategorised"),
        "expect_no_answer": expect_no_answer,
        "status": "ok",
    }
    timings = {}
    entry = None
    stage = "labels"

    try:
        # Check the labels first, so a typo does not cost any API calls.
        evidence = []

        if not expect_no_answer:
            evidence = evidence_spans(text, item["evidence"])
            reachable = set().union(
                *(covered_evidence(span, evidence) for span in spans)
            )
            result["unreachable_evidence"] = len(evidence) - len(reachable)

        stage = "retrieval"

        if rescore:
            if cached is None:
                raise ValueError("No cached result for this question.")
            retrieved, reranked = cached["retrieved"], cached["reranked"]
        else:
            retrieved = live_retrieval(question, document_id, timings)

        if not retrieved:
            raise ValueError("No chunks retrieved. Is the document stored?")

        for chunk in retrieved:
            index = chunk["chunk_index"]
            if not 0 <= index < len(chunks) or chunks[index] != chunk["text"]:
                raise ValueError(
                    "Stored chunks differ from the local document. "
                    "Run again without --skip-ingest."
                )

        if not rescore:
            stage = "rerank"
            result["cost_usd"] = estimate_cost(0, 0, rerank_searches=1)
            reranked = live_rerank(question, retrieved, timings)
            timings["retrieval_total_s"] = (
                timings.get("embedding_s", 0.0)
                + timings["search_s"]
                + timings["rerank_s"]
            )
            entry = {"retrieved": retrieved, "reranked": reranked}

        kept = production_view(reranked)
        result["chunks_kept"] = len(kept)

        if not expect_no_answer:
            views = {
                "vector": (retrieved, KS),
                "reranked": (reranked, KS),
                "production": (kept, PRODUCTION_KS),
            }

            for name, (ranked, ks) in views.items():
                relevance = [
                    covered_evidence(spans[c["chunk_index"]], evidence)
                    for c in ranked
                ]
                result[name] = ranking_metrics(relevance, len(evidence), ks)

        if generate:
            stage = "generation"
            info = {}
            start = time.perf_counter()

            with capture_model_info(info):
                answer, usage = generator.generate_answer_with_usage(question, kept)

            # With no chunks kept the LLM is not called: nothing to time.
            if info:
                timings["generation_s"] = time.perf_counter() - start
                timings["end_to_end_s"] = (
                    timings["retrieval_total_s"] + timings["generation_s"]
                )
                result.update(info)

            result["answer"] = answer
            result["cost_usd"] = estimate_cost(
                usage["prompt_tokens"], usage["output_tokens"]
            )

            if expect_no_answer:
                result["passed"] = is_no_answer(answer)
            else:
                cited = generator.extract_cited_numbers(answer, len(kept))
                result["has_citation"] = bool(cited)
                result["passed"] = (
                    bool(cited)
                    and keywords_present(answer, item.get("expected_keywords", []))
                    and not is_no_answer(answer)
                )

    except Exception as error:
        result["status"] = "error"
        result["error_stage"] = stage
        result["error"] = f"{type(error).__name__}: {error}"[:300]

    # Kept separate from the quality result; stripped out before saving it.
    result["timings"] = timings

    return result, entry


# ---------------- SUMMARIES ----------------

def summarize(results: list[dict]) -> dict:
    """Overall metrics, plus the same metrics for each question category."""

    summary = summarize_group(results)
    categories = dict.fromkeys(r.get("category", "uncategorised") for r in results)
    summary["by_category"] = {
        name: summarize_group(
            [r for r in results if r.get("category", "uncategorised") == name]
        )
        for name in categories
    }

    return summary


def summarize_group(results: list[dict]) -> dict:
    """Quality metrics. Errored stages are reported, not counted as misses."""

    answerable = [r for r in results if not r["expect_no_answer"]]
    unanswerable = [r for r in results if r["expect_no_answer"]]
    scored = [r for r in answerable if "vector" in r]

    summary = {
        "questions": len(results),
        "errors": sum(1 for r in results if r["status"] == "error"),
        "success_rate": mean([float(r["status"] == "ok") for r in results]),
        "scored_answerable": len(scored),
        "total_answerable": len(answerable),
    }

    for view in ("vector", "reranked", "production"):
        keys = scored[0][view].keys() if scored else []
        summary[view] = {key: mean([r[view][key] for r in scored]) for key in keys}

    refused = [r for r in unanswerable if "chunks_kept" in r]
    summary["false_refusals"] = [
        sum(1 for r in scored if r["chunks_kept"] == 0), len(scored)
    ]
    summary["correct_refusals"] = [
        sum(1 for r in refused if r["chunks_kept"] == 0), len(refused)
    ]
    summary["false_refusal_rate"] = mean(
        [float(r["chunks_kept"] == 0) for r in scored]
    )
    summary["correct_refusal_rate"] = mean(
        [float(r["chunks_kept"] == 0) for r in unanswerable if "chunks_kept" in r]
    )

    answered = [r for r in results if "passed" in r]

    if answered:
        yes = [r for r in answered if not r["expect_no_answer"]]
        no = [r for r in answered if r["expect_no_answer"]]
        summary["generation"] = {
            "citation_rate": mean([float(r["has_citation"]) for r in yes]),
            "answer_success_rate": mean([float(r["passed"]) for r in yes]),
            "no_answer_accuracy": mean([float(r["passed"]) for r in no]),
        }

    return summary


def summarize_latency(results: list[dict]) -> dict:
    """p50 / p95 / mean per stage, from live calls only."""

    summary = {}

    for stage in STAGES:
        values = [r["timings"][stage] for r in results if stage in r["timings"]]

        if values:
            summary[stage] = {
                "n": len(values),
                "p50": round(percentile(values, 50), 3),
                "p95": round(percentile(values, 95), 3),
                "mean": round(mean(values), 3),
            }

    return summary


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def quality_table(summary: dict) -> list[str]:
    lines = [
        "| Metric | Vector order | Reranked | Production (cutoff + top-3) |",
        "|---|---|---|---|",
    ]
    names = [f"{m}@{k}" for m in ("hit", "recall") for k in KS] + ["mrr"]

    for name in names:
        cells = []

        for view in ("vector", "reranked", "production"):
            value = summary[view].get(name)

            if value is None:
                cells.append("n/a")
            elif name == "mrr":
                cells.append(f"{value:.2f}")
            else:
                cells.append(percent(value))

        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    return lines


def category_tables(summary: dict) -> list[str]:
    lines = [
        "## Retrieval by category",
        "",
        "| Category | View | Scored | Hit@1 | Hit@3 | Recall@3 | Recall@5 | MRR |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for name, group in summary["by_category"].items():
        for view in ("vector", "reranked", "production"):
            m = group[view]

            if not m:
                continue

            lines.append(
                f"| {name} | {view} | {group['scored_answerable']} "
                f"| {percent(m['hit@1'])} | {percent(m['hit@3'])} "
                f"| {percent(m['recall@3'])} | {percent(m.get('recall@5'))} "
                f"| {m['mrr']:.2f} |"
            )

    lines += [
        "",
        "## Success and refusals by category",
        "",
        "| Category | Questions | Evaluated without error | False refusals "
        "| Correct refusals |",
        "|---|---|---|---|---|",
    ]

    def count(pair):
        return f"{pair[0]}/{pair[1]}" if pair[1] else "-"

    for name, group in [*summary["by_category"].items(), ("**all**", summary)]:
        lines.append(
            f"| {name} | {group['questions']} "
            f"| {group['questions'] - group['errors']}/{group['questions']} "
            f"({percent(group['success_rate'])}) "
            f"| {count(group['false_refusals'])} "
            f"| {count(group['correct_refusals'])} |"
        )

    return lines


def write_markdown(path: Path, results: list[dict], summary: dict, document: str) -> None:
    lines = [
        "# Evaluation results",
        "",
        f"Document: `{document}` | chunk size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP} | "
        f"top-{TOP_K}, keep top-{TOP_N}, min relevance {MIN_RELEVANCE_SCORE} | "
        f"a chunk is relevant if it holds at least {MIN_EVIDENCE_COVERAGE:.0%} "
        "of an evidence passage",
        "",
        f"Questions: {summary['questions']} | errors: {summary['errors']} | "
        f"evaluation success rate: {percent(summary['success_rate'])} | "
        f"answerable scored: {summary['scored_answerable']} of "
        f"{summary['total_answerable']}",
        "",
        *quality_table(summary),
        "",
        f"False refusals: {percent(summary['false_refusal_rate'])} | "
        f"correct refusals (retrieval level): "
        f"{percent(summary['correct_refusal_rate'])}",
    ]

    if "generation" in summary:
        g = summary["generation"]
        lines += [
            "",
            f"Answers with a citation: {percent(g['citation_rate'])} | "
            f"answer success: {percent(g['answer_success_rate'])} | "
            f"no-answer accuracy: {percent(g['no_answer_accuracy'])}",
        ]

    lines += ["", *category_tables(summary)]
    lines += ["", "## Questions", "", "| # | Question | Status |", "|---|---|---|"]

    for number, r in enumerate(results, start=1):
        if r["status"] == "error":
            status = f"ERROR ({r['error_stage']})"
        elif "passed" in r:
            status = "PASS" if r["passed"] else "FAIL"
        else:
            status = "scored"

        lines.append(f"| {number} | {r['question']} | {status} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------- LABEL REVIEW (no API calls) ----------------

HEADING = re.compile(
    r"^(ABSTRACT|CHAPTER \d.*|\d\.\d+(?:\.\d+)? [A-Z].*|APPENDIX [A-Z].*|A\.\d .*)$",
    re.MULTILINE,
)
STOPWORDS = set(
    "a an and are as at be but by can did do does for from had has have how if in "
    "into is it its of on one or so than that the their them there they this to "
    "was were what when where which who why will with would".split()
)


def headings(text: str, pattern: re.Pattern) -> list[tuple[int, str]]:
    """(position in the normalised document, label) for every match."""

    return [
        (len(normalise(text[:m.start()])), m.group(1).strip())
        for m in pattern.finditer(text)
    ]


def label_at(marks: list[tuple[int, str]], position: int) -> str:
    found = [label for start, label in marks if start <= position]

    return found[-1] if found else "-"


def word_overlap(question: str, passages: list[str]) -> float:
    """Share of the question's content words that also occur in the evidence."""

    def stems(value):
        return {
            word[:5] for word in re.findall(r"[a-z0-9]+", value.casefold())
            if word not in STOPWORDS and len(word) > 1
        }

    asked = stems(question)

    return len(asked & stems(" ".join(passages))) / len(asked) if asked else 0.0


def write_label_review(path, gold, text, chunks, spans) -> int:
    """Show where every label is found. Return the number of problems."""

    pages = headings(text, re.compile(r"^--- Page (\d+) ---$", re.MULTILINE))
    sections = headings(text, HEADING)
    lines = ["# Label review", "", f"{len(gold)} questions, {len(chunks)} chunks.", ""]
    problems = 0

    for number, item in enumerate(gold, start=1):
        category = item.get("category", "uncategorised")
        lines += [f"## {number}. [{category}] {item['question']}", ""]

        if item.get("expect_no_answer"):
            lines += [f"Not answered in the document: {item.get('note', '')}", ""]
            continue

        first_sections, passages = [], []

        try:
            evidence = evidence_spans(text, item["evidence"])
        except ValueError as error:
            problems += 1
            lines += [f"**PROBLEM:** {error}", ""]
            continue

        for index, entry in enumerate(item["evidence"]):
            alternatives = [entry] if isinstance(entry, str) else entry
            lines.append(f"Evidence {index + 1} (any one of these):")

            for passage in alternatives:
                passages.append(passage)
                position = evidence_spans(text, [passage])[0][0][0]
                where = label_at(sections, position)
                lines.append(
                    f"- p.{label_at(pages, position)}, {where}: \"{passage}\""
                )

            first_sections.append(label_at(sections, evidence[index][0][0]))
            covering = [
                i for i, span in enumerate(spans)
                if index in covered_evidence(span, evidence)
            ]
            lines += [f"- chunks that satisfy it: {covering or 'NONE'}", ""]
            problems += not covering

        if category == "multi_passage" and len(set(first_sections)) < 2:
            problems += 1
            lines += ["**PROBLEM:** evidence is not from different sections.", ""]

        lines += [
            f"Shared words between question and evidence: "
            f"{word_overlap(item['question'], passages):.0%}",
            "",
        ]

    path.write_text("\n".join(lines), encoding="utf-8")

    return problems


# ---------------- SETUP ----------------

def load_gold(path: Path) -> list[dict]:
    gold = json.loads(path.read_text(encoding="utf-8"))
    seen = set()

    for number, item in enumerate(gold, start=1):
        question = item.get("question", "").strip()

        if not question or question in seen:
            raise ValueError(f"Item {number}: missing or duplicate question.")

        seen.add(question)

        if not item.get("expect_no_answer") and not (
            isinstance(item.get("evidence"), list) and item["evidence"]
        ):
            raise ValueError(f"Item {number}: needs a non-empty 'evidence' list.")

    return gold


def fingerprint(text: str) -> str:
    """Anything that changes retrieval or rerank output invalidates the cache."""

    settings = [
        text, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K,
        EMBEDDING_MODEL, EMBEDDING_DIMENSION, RERANK_MODEL,
    ]

    return hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Mini RAG evaluation.")
    parser.add_argument("--document", default=str(EVAL_DIR / "sample_document.txt"))
    parser.add_argument("--gold", default=str(EVAL_DIR / "questions.json"))
    parser.add_argument("--output-dir", default=str(EVAL_DIR))
    parser.add_argument("--generate", action="store_true",
                        help="also generate answers (uses LLM calls)")
    parser.add_argument("--collection", default=EVAL_COLLECTION,
                        help="Qdrant collection used only for evaluation")
    parser.add_argument("--check-labels", action="store_true",
                        help="write label_review.md and stop, no API calls")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score cached retrieval results, no API calls")
    parser.add_argument("--skip-ingest", action="store_true",
                        help="document is already stored; do not embed it again")
    parser.add_argument("--embed-rpm", type=int, default=80,
                        help="max chunks embedded per minute during ingestion")
    parser.add_argument("--embed-batch", type=int, default=20,
                        help="chunks per embedding request during ingestion")
    parser.add_argument("--max-retries", type=int, default=5,
                        help="retries per batch after a 429 error")
    parser.add_argument("--max-retry-wait", type=float, default=120.0,
                        help="give up if the API asks to wait longer (seconds)")
    parser.add_argument("--delay", type=float, default=4.0,
                        help="seconds to wait before each question (rate limits)")
    parser.add_argument("--cleanup", action="store_true",
                        help="delete the evaluation document from Qdrant afterwards")
    args = parser.parse_args(argv)

    if args.embed_rpm < 1 or args.embed_batch < 1 or args.max_retries < 0:
        parser.error("rate limit and retry settings must be positive")

    if args.rescore and (args.generate or args.cleanup or args.skip_ingest):
        parser.error("--rescore cannot be combined with live-run options")

    if args.collection == vector_store.COLLECTION_NAME:
        parser.error("--collection must differ from the app's collection")

    with evaluation_collection(args.collection):
        return run(args)


def run(args: argparse.Namespace) -> int:
    document_path = Path(args.document)
    document_name = document_path.name
    document_id = make_document_id(document_name)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / ".eval_cache.json"

    gold = load_gold(Path(args.gold))
    text = load_document_text(document_path)
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    spans = chunk_spans(text, chunks)
    if args.check_labels:
        review = output_dir / "label_review.md"
        problems = write_label_review(review, gold, text, chunks, spans)
        print(f"Wrote {review}: {len(gold)} questions, {problems} problems.")
        return 1 if problems else 0

    key = fingerprint(text)
    cache = {"fingerprint": key, "questions": {}}

    if args.rescore:
        if not cache_path.exists():
            sys.exit("No cache found. Do a live run first.")

        cache = json.loads(cache_path.read_text(encoding="utf-8"))

        if cache.get("fingerprint") != key:
            sys.exit("Cache is stale (document or settings changed). Do a live run.")
    else:
        print(f"Using Qdrant collection: {args.collection}")

        try:
            ensure_collection(args.collection)
        except Exception as error:
            sys.exit(f"Could not prepare the collection: {error}")

        if not args.skip_ingest:
            print(f"Ingesting {document_name} ({len(chunks)} chunks) ...")

            try:
                with throttled_embeddings(
                    output_dir / ".embedding_cache.json",
                    RateLimiter(args.embed_rpm),
                    args.embed_batch,
                    args.max_retries,
                    args.max_retry_wait,
                ):
                    store_chunks(chunks, document_name)
            except Exception as error:
                sys.exit(f"Ingestion failed, nothing was evaluated: {error}")

        try:
            verify_ingestion(
                get_qdrant_client(), args.collection, document_id, chunks
            )
        except Exception as error:
            sys.exit(f"Document check failed, nothing was evaluated: {error}")

        print(f"Verified {len(chunks)} stored chunks.")

        # Untimed warm-up, so client setup does not count as latency.
        try:
            first = gold[0]["question"]
            warm = retriever.retrieve_chunks(
                query=first, top_k=TOP_K, document_id=document_id
            )
            rerank_chunks(first, warm, top_n=1)
        except Exception as error:
            print(f"Warm-up failed (continuing): {error}")

    results = []

    for item in gold:
        if not args.rescore:
            time.sleep(args.delay)

        result, entry = evaluate_question(
            item, document_id, text, chunks, spans,
            cached=cache["questions"].get(item["question"]),
            rescore=args.rescore,
            generate=args.generate,
        )
        results.append(result)

        if entry:
            cache["questions"][item["question"]] = entry
            write_json(cache_path, cache)  # save progress after every question

        if result["status"] == "error":
            print(f"[ERROR] {item['question']}")
            print(f"        {result['error_stage']}: {result['error'][:200]}")
        else:
            print(f"[ok]    {item['question']}")

    summary = summarize(results)
    latency = summarize_latency(results)

    # A re-score writes its own files and never touches latency numbers.
    name = "results_rescored" if args.rescore else "results"
    clean = [{k: v for k, v in r.items() if k != "timings"} for r in results]
    write_json(output_dir / f"{name}.json", {"summary": summary, "results": clean})
    write_markdown(output_dir / f"{name}.md", results, summary, document_name)

    print("\n" + "\n".join(quality_table(summary)))
    print(f"\nErrors: {summary['errors']} of {summary['questions']}")

    if not args.rescore:
        write_json(output_dir / "latency.json", {
            "generate": args.generate,
            "summary": latency,
            "per_question": [
                {
                    "question": r["question"],
                    "status": r["status"],
                    "model": r.get("model"),
                    "thought_tokens": r.get("thought_tokens"),
                    **{k: round(v, 3) for k, v in r["timings"].items()},
                }
                for r in results
            ],
        })
        print("\nStage latency in seconds (live calls only):")

        for stage, s in latency.items():
            print(f"  {stage:<18} p50 {s['p50']:.2f}  p95 {s['p95']:.2f}  n={s['n']}")

    if args.cleanup:
        try:
            delete_document(document_id)
            print("Removed the evaluation document from Qdrant.")
        except Exception as error:
            print(f"Cleanup failed: {error}")

    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
