"""
One controlled query rewriting experiment with two acceptance gates fixed in code.

  python -m scripts.run_rewrite_experiment check     is the model usable?
  python -m scripts.run_rewrite_experiment rank      gate 1 (no rerank calls)
  python -m scripts.run_rewrite_experiment compare   gate 2 (only if gate 1 passed)

Each takes --document, --gold and --name (check needs none). The app is unchanged.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from google.genai import types

from scripts import run_depth_experiment as exp
from scripts import run_eval
from scripts.eval_ingest import (
    RateLimiter, embed_with_retry, save_cache, verify_ingestion,
)
from src import retriever
from src.clients import get_gemini_client, get_qdrant_client
from src.embeddings import EMBEDDING_DIMENSION, MODEL_NAME as EMBEDDING_MODEL
from src.eval_utils import covered_evidence, mean, percentile, ranking_metrics
from src.generator import MODEL_NAME as REWRITE_MODEL
from src.metrics import LLM_INPUT_PRICE_PER_MILLION, LLM_OUTPUT_PRICE_PER_MILLION

PROMPT = """Rewrite the question as one to three short search queries for finding passages
in a technical document. Use formal terminology. If it asks more than one thing,
write one query per part. Do not answer it or add facts. Return a JSON list."""

TOP_K = 5
MAX_REWRITES = 3
RRF_K = 60
# The original query weighs as much as ALL its rewrites put together.
ORIGINAL_WEIGHT = 1.0
REWRITES_TOTAL_WEIGHT = 1.0

# Acceptance gates, fixed before any result was seen.
MIN_GAIN = 0.05
MAX_LOSSES = 1

STOP = ("Retain the existing retrieval configuration and stop further "
        "retrieval optimisation.")


# ---------------- API CALLS ----------------

def call_with_retry(call, label: str, limiter, sleep=time.sleep):
    """The shared 429 handling, plus a few retries for 503 (model busy)."""

    for attempt in range(4):
        try:
            return embed_with_retry(
                lambda _: call(), [label], limiter, 5, 120
            )
        except Exception as error:
            if getattr(error, "code", None) != 503 or attempt == 3:
                raise

            sleep(5 * 2 ** attempt)


def clean_queries(raw: str, question: str) -> list[str]:
    """Up to three distinct queries that differ from the original."""

    data = json.loads(raw)

    if not isinstance(data, list) or not all(isinstance(q, str) for q in data):
        raise ValueError(f"Expected a JSON list of strings, got: {raw[:100]}")

    seen = {" ".join(question.split()).casefold()}
    queries = []

    for query in data:
        key = " ".join(query.split()).casefold()

        if key and key not in seen:
            seen.add(key)
            queries.append(query.strip())

    return queries[:MAX_REWRITES]


def request_rewrite(question: str) -> dict:
    """One model call. No fallback model: the experiment tests one model."""

    start = time.perf_counter()
    response = get_gemini_client().models.generate_content(
        model=REWRITE_MODEL,
        contents=f"{PROMPT}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    latency = time.perf_counter() - start
    usage = getattr(response, "usage_metadata", None)
    count = lambda name: getattr(usage, name, 0) or 0

    return {
        "queries": clean_queries(response.text, question),
        "latency_s": round(latency, 3),
        "input_tokens": count("prompt_token_count"),
        # Thinking tokens are billed as output.
        "output_tokens": count("candidates_token_count")
        + count("thoughts_token_count"),
        "model_version": getattr(response, "model_version", None),
    }


def check_model() -> int:
    try:
        get_gemini_client().models.get(model=REWRITE_MODEL)
        result = request_rewrite("What is a neural network and how is it trained?")
    except Exception as error:
        print(f"Model {REWRITE_MODEL} is NOT usable with this key: "
              f"{type(error).__name__}: {str(error)[:300]}")
        return 1

    print(f"Model {REWRITE_MODEL} works (served as {result['model_version']}).")
    print("Sample rewrites:", result["queries"])

    return 0


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def make_rewrites(gold, folder: Path, llm_rpm: int) -> tuple[dict, dict]:
    """Rewrites are saved after every call and never regenerated."""

    path = folder / "rewrites.json"
    cache, errors = load_json(path), {}
    limiter = RateLimiter(llm_rpm)

    for number, item in enumerate(gold, start=1):
        question = item["question"]

        if question in cache:
            continue

        try:
            cache[question] = call_with_retry(
                lambda: request_rewrite(question), question, limiter
            )
            save_cache(path, cache)
            print(f"  Q{number} rewritten")
        except Exception as error:
            errors[number] = f"{type(error).__name__}: {error}"[:300]
            print(f"  Q{number} ERROR: {errors[number]}")

    return cache, errors


def rewrite_vectors(rewrites: dict, folder: Path) -> dict:
    """query -> {"vector", "latency_s"}. Latency excludes rate-limit waits."""

    path = folder / ".rewrite_embeddings.json"
    cache = load_json(path)
    limiter = RateLimiter(80)

    def key(query):
        settings = [EMBEDDING_MODEL, EMBEDDING_DIMENSION, "QUERY", query]
        return hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()

    def timed(query):
        start = time.perf_counter()
        vector = retriever.generate_embedding(query)
        return {"vector": vector,
                "latency_s": round(time.perf_counter() - start, 3)}

    queries = [q for entry in rewrites.values() for q in entry["queries"]]

    for query in queries:
        if key(query) not in cache:
            cache[key(query)] = call_with_retry(
                lambda: timed(query), query, limiter
            )
            save_cache(path, cache)

    return {query: cache[key(query)] for query in queries}


# ---------------- FUSION ----------------

def fuse(original: list[int], rewrites: list[list[int]]) -> list[int]:
    """
    Weighted reciprocal rank fusion of full rankings. More rewrites do not mean
    more influence: they share one weight equal to the original's.
    """

    if not rewrites:
        return list(original)

    weighted = [(ORIGINAL_WEIGHT, original)] + [
        (REWRITES_TOTAL_WEIGHT / len(rewrites), ranking) for ranking in rewrites
    ]
    scores = dict.fromkeys(original, 0.0)

    for weight, ranking in weighted:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk] += weight / (RRF_K + rank)

    position = {chunk: rank for rank, chunk in enumerate(original)}

    return sorted(scores, key=lambda c: (-scores[c], position[c]))


def candidate_recall(data, number: int, chunks: list[int]) -> float:
    evidence = data["evidence"][number - 1]
    relevance = [covered_evidence(data["spans"][c], evidence) for c in chunks]

    return ranking_metrics(relevance, len(evidence), (TOP_K,))[f"recall@{TOP_K}"]


# ---------------- COST AND LATENCY ----------------

def cost_report(rewrites: dict, vectors: dict) -> dict:
    entries = list(rewrites.values())
    input_tokens = sum(e["input_tokens"] for e in entries)
    output_tokens = sum(e["output_tokens"] for e in entries)
    llm_cost = (input_tokens * LLM_INPUT_PRICE_PER_MILLION
                + output_tokens * LLM_OUTPUT_PRICE_PER_MILLION) / 1_000_000

    def stats(values):
        return {"n": len(values), "p50": percentile(values, 50),
                "p95": percentile(values, 95), "mean": mean(values)}

    added = [
        e["latency_s"] + sum(vectors[q]["latency_s"] for q in e["queries"])
        for e in entries
    ]

    return {
        "note": "Extra cost of rewriting only. Measured once, from a local "
                "machine, excluding rate-limit waits and the extra vector "
                "searches. Prices are the placeholders in src/metrics.py.",
        "rewrite_latency_s": stats([e["latency_s"] for e in entries]),
        "rewrite_embedding_latency_s": stats(
            [v["latency_s"] for v in vectors.values()]
        ),
        "added_latency_per_question_s_sequential": stats(added),
        "llm_calls": len(entries),
        "extra_embedding_calls": len(vectors),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_llm_cost_usd": round(llm_cost, 6),
        "estimated_llm_cost_per_question_usd": round(
            llm_cost / len(entries), 8) if entries else None,
        "embedding_price": "not included: no price in src/metrics.py",
    }


# ---------------- GATE 1: CANDIDATES ----------------

def run_rank(args, data, folder) -> int:
    rewrites, errors = make_rewrites(data["gold"], folder, args.llm_rpm)

    if errors:
        print(f"\n{len(errors)} rewrites failed. No decision: run 'rank' again "
              "(finished ones are kept).")
        return 1

    originals = exp.question_vectors(
        data["gold"],
        Path(args.experiments_dir) / ".question_embeddings.json",
    )
    extra = rewrite_vectors(rewrites, folder)
    stored = exp.stored_vectors(
        get_qdrant_client(), args.collection, data["document_id"]
    )
    questions, gains, losses, before, after = [], {}, {}, [], []

    for number, item in enumerate(data["gold"], start=1):
        question = item["question"]
        queries = rewrites[question]["queries"]
        original = exp.rank_all(originals[question], stored)
        fused = fuse(original, [
            exp.rank_all(extra[q]["vector"], stored) for q in queries
        ])
        row = {"question_number": number, "question": question,
               "rewrites": queries, "original_top": original[:TOP_K],
               "fused_top": fused[:TOP_K]}

        if data["evidence"][number - 1]:
            old = candidate_recall(data, number, original[:TOP_K])
            new = candidate_recall(data, number, fused[:TOP_K])
            before.append(old)
            after.append(new)
            row.update(recall_before=old, recall_after=new)

            if new != old:
                (gains if new > old else losses)[number] = round(new - old, 3)

        questions.append(row)

    gain = mean(after) - mean(before)
    passed = gain >= MIN_GAIN - 1e-9 and len(losses) <= MAX_LOSSES
    result = {
        "passed": passed,
        "candidate_recall@5_original": mean(before),
        "candidate_recall@5_fused": mean(after),
        "gain": round(gain, 4),
        "gains": gains,
        "losses": losses,
        "questions": questions,
    }
    run_eval.write_json(folder / "gate1.json", result)
    run_eval.write_json(folder / "cost.json", cost_report(rewrites, extra))
    report = [
        "# Query rewriting: gate 1 (candidates)", "",
        f"Candidate Recall@5: {mean(before):.2%} -> {mean(after):.2%} "
        f"({gain * 100:+.2f} points)",
        f"Gained: {gains or 'none'}", f"Lost: {losses or 'none'}",
        f"Rule: gain >= {MIN_GAIN * 100:.0f} points and at most "
        f"{MAX_LOSSES} question worse.",
        "", f"**{'PASSED: run compare.' if passed else 'FAILED. ' + STOP}**",
    ]
    (folder / "gate1.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(line for line in report if line))

    return 0


# ---------------- GATE 2: PRODUCTION METRICS ----------------

def production_row(data, number: int, candidates: list, reranked: list) -> dict:
    item = data["gold"][number - 1]
    evidence = data["evidence"][number - 1]
    kept = run_eval.production_view(reranked)
    row = {"category": item.get("category", "uncategorised"),
           "expect_no_answer": item.get("expect_no_answer", False),
           "chunks_kept": len(kept)}

    if evidence:
        row["candidate_recall"] = candidate_recall(data, number, candidates)
        row.update(ranking_metrics(
            [covered_evidence(data["spans"][c["chunk_index"]], evidence)
             for c in kept],
            len(evidence), run_eval.PRODUCTION_KS,
        ))

    return row


def run_compare(args, data, folder) -> int:
    gate1 = load_json(folder / "gate1.json")

    if not gate1:
        sys.exit("Run the 'rank' step first.")

    if not gate1["passed"]:
        sys.exit("Gate 1 failed. " + STOP)

    baseline = load_json(args.baseline_cache).get("questions")

    if not baseline:
        sys.exit(f"Baseline cache not found: {args.baseline_cache}")

    path = folder / ".rerank_cache.json"
    cache, errors = load_json(path), {}
    base_rows, new_rows = {}, {}
    document_name = Path(args.document).name

    for entry in gate1["questions"]:
        number, question = entry["question_number"], entry["question"]
        saved = baseline[question]
        old = [c["chunk_index"] for c in saved["retrieved"]]

        if old != entry["original_top"]:
            sys.exit(f"Q{number}: baseline cache does not match these vectors.")

        candidates = [
            {"chunk_index": i, "text": data["chunks"][i],
             "document_name": document_name,
             "document_id": data["document_id"]}
            for i in entry["fused_top"]
        ]

        try:
            if set(old) == set(entry["fused_top"]):
                reranked = saved["reranked"]  # same chunks, same scores
            else:
                if question not in cache:
                    # Rerank with the ORIGINAL question.
                    cache[question] = exp.rerank_all(
                        question, candidates, args.delay
                    )
                    save_cache(path, cache)
                    print(f"  Q{number} reranked")

                reranked = cache[question]
        except Exception as error:
            errors[number] = f"{type(error).__name__}: {error}"[:300]
            print(f"  Q{number} ERROR: {errors[number]}")
            continue

        base_rows[number] = production_row(data, number, old, saved["reranked"])
        new_rows[number] = production_row(
            data, number, entry["fused_top"], reranked
        )

    if errors:
        print(f"\n{len(errors)} questions failed. No decision: run 'compare' again.")
        return 1

    decision = exp.decide(
        {TOP_K: base_rows, "rewrite": new_rows}, MIN_GAIN, MAX_LOSSES
    )
    change = decision["comparisons"]["rewrite"]
    accepted = not change["failed_rules"]
    summaries = {"baseline": exp.summarise_rows(base_rows),
                 "rewrite": exp.summarise_rows(new_rows)}
    run_eval.write_json(folder / "gate2.json", {
        "passed": accepted, "summaries": summaries, "comparison": change,
    })
    names = ["recall@3", "candidate_recall", "recall@1", "hit@1", "mrr",
             "false_refusals", "correct_refusals"]
    lines = ["# Query rewriting: gate 2 (production view)", "",
             "| Metric | Baseline | Rewrite |", "|---|---|---|"]
    lines += [f"| {n} | {summaries['baseline'][n]:.4g} "
              f"| {summaries['rewrite'][n]:.4g} |" for n in names]
    lines += [
        "", f"Gained: {change['gains'] or 'none'}",
        "", f"Lost: {change['losses'] or 'none'}",
        "", f"Rules failed: {', '.join(change['failed_rules']) or 'none'}",
        "", "**PASSED on the tuning set. Validate on unseen questions before "
            "changing the app.**" if accepted else f"**FAILED. {STOP}**",
    ]
    (folder / "gate2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))

    return 0


# ---------------- COMMAND LINE ----------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query rewriting experiment.")
    parser.add_argument("step", choices=["check", "rank", "compare"])
    parser.add_argument("--document")
    parser.add_argument("--gold")
    parser.add_argument("--name")
    parser.add_argument("--experiments-dir",
                        default=str(run_eval.EVAL_DIR / "brain_tumor" / "experiments"))
    parser.add_argument("--baseline-cache", type=Path,
                        default=run_eval.EVAL_DIR / "brain_tumor" / ".eval_cache.json")
    parser.add_argument("--collection", default=run_eval.EVAL_COLLECTION)
    parser.add_argument("--llm-rpm", type=int, default=10,
                        help="rewrite calls per minute")
    parser.add_argument("--delay", type=float, default=8.0,
                        help="seconds before each rerank call")
    args = parser.parse_args(argv)

    if args.step == "check":
        return check_model()

    if not (args.document and args.gold and args.name):
        parser.error("--document, --gold and --name are required")

    data = exp.load_data(args)
    folder = Path(args.experiments_dir) / args.name
    exp.prepare_folder(folder, {
        "experiment": "query-rewrite", "model": REWRITE_MODEL, "prompt": PROMPT,
        "top_k": TOP_K, "max_rewrites": MAX_REWRITES, "rrf_k": RRF_K,
        "original_weight": ORIGINAL_WEIGHT,
        "rewrites_total_weight": REWRITES_TOTAL_WEIGHT,
        "min_gain": MIN_GAIN, "max_losses": MAX_LOSSES,
        "data": exp.experiment_config(data, [TOP_K]),
    })

    with run_eval.evaluation_collection(args.collection):
        try:
            verify_ingestion(get_qdrant_client(), args.collection,
                             data["document_id"], data["chunks"])
        except Exception as error:
            sys.exit(f"Document check failed: {error}")

        step = run_rank if args.step == "rank" else run_compare

        return step(args, data, folder)


if __name__ == "__main__":
    sys.exit(main())
