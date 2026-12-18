"""
Compare vector candidate depths. Final top-N and relevance threshold are fixed.

  Step 1 (no rerank calls): where does the evidence rank among ALL chunks?
    python -m scripts.run_depth_experiment rank --document X --gold Y --name depth-v1

  Step 2 (only if step 1 says it is worth it):
    python -m scripts.run_depth_experiment compare --document X --gold Y --name depth-v1

Never writes to the baseline folder. Measures quality only, never latency.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from scripts import run_eval
from scripts.eval_ingest import (
    RateLimiter, embed_with_retry, save_cache, verify_ingestion,
)
from src import retriever
from src.clients import get_qdrant_client
from src.embeddings import EMBEDDING_DIMENSION, MODEL_NAME as EMBEDDING_MODEL
from src.eval_utils import (
    MIN_EVIDENCE_COVERAGE, chunk_spans, covered_evidence, evidence_spans,
    mean, normalise, ranking_metrics,
)
from src.reranker import MIN_RELEVANCE_SCORE, MODEL_NAME as RERANK_MODEL, rerank_chunks
from src.text_chunker import chunk_text
from src.vector_store import make_document_id

BASE_DEPTH = 5
# Rerank scores closer than this are treated as identical.
SCORE_TOLERANCE = 0.001


# ---------------- LOADING ----------------

def load_data(args) -> dict:
    document = Path(args.document)
    text = run_eval.load_document_text(document)
    chunks = chunk_text(text, run_eval.CHUNK_SIZE, run_eval.CHUNK_OVERLAP)
    gold = run_eval.load_gold(Path(args.gold))
    normalised = normalise(text)
    spans = chunk_spans(text, chunks)

    def page(start):
        # Page markers look like "--- page 7 ---" after normalising.
        marker = normalised.rfind("--- page ", 0, start + 12)
        return int(normalised[marker + 9:].split()[0]) if marker >= 0 else None

    return {
        "text": text,
        "chunks": chunks,
        "spans": spans,
        "pages": [page(start) for start, _ in spans],
        "gold": gold,
        "evidence": [
            evidence_spans(text, q["evidence"])
            if not q.get("expect_no_answer") else []
            for q in gold
        ],
        "document_id": make_document_id(document.name),
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def experiment_config(data: dict, depths: list[int]) -> dict:
    def digest(value):
        return hashlib.sha256(json.dumps(value).encode("utf-8")).hexdigest()

    return {
        "depths": depths,
        "top_n": run_eval.TOP_N,
        "min_relevance": MIN_RELEVANCE_SCORE,
        "min_evidence_coverage": MIN_EVIDENCE_COVERAGE,
        "chunk_size": run_eval.CHUNK_SIZE,
        "chunk_overlap": run_eval.CHUNK_OVERLAP,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "rerank_model": RERANK_MODEL,
        "document_sha256": digest(data["text"]),
        "dataset_sha256": digest(data["gold"]),
    }


def prepare_folder(folder: Path, config: dict) -> None:
    """One folder per experiment: refuse to mix different settings."""

    path = folder / "config.json"

    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved.pop("git_commit", None)

        if saved != config:
            sys.exit(f"{folder} holds a different experiment. Use a new --name.")
    else:
        if folder.exists() and any(folder.iterdir()):
            sys.exit(f"{folder} is not empty. Use a new --name.")

        folder.mkdir(parents=True, exist_ok=True)
        run_eval.write_json(path, {**config, "git_commit": git_commit()})


# ---------------- QUESTION EMBEDDINGS AND RETRIEVAL ----------------

def question_vectors(gold: list[dict], path: Path) -> dict:
    """Embed each question once, ever. Saved after every call."""

    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    limiter = RateLimiter(80)

    def key(question):
        settings = [EMBEDDING_MODEL, EMBEDDING_DIMENSION, "QUERY", question]
        return hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()

    for item in gold:
        question = item["question"]

        if key(question) not in cache:
            cache[key(question)] = embed_with_retry(
                lambda batch: [retriever.generate_embedding(batch[0])],
                [question], limiter, 5, 120,
            )[0]
            save_cache(path, cache)

    return {item["question"]: cache[key(item["question"])] for item in gold}


@contextmanager
def saved_embedding(vector):
    """Let the app's retriever run with a saved question vector."""

    original = retriever.generate_embedding
    retriever.generate_embedding = lambda *args, **kwargs: vector

    try:
        yield
    finally:
        retriever.generate_embedding = original


def retrieve(question, vector, depth, document_id) -> list[dict]:
    with saved_embedding(vector):
        return retriever.retrieve_chunks(
            query=question, top_k=depth, document_id=document_id
        )


def stored_vectors(client, collection: str, document_id: str) -> dict:
    """chunk_index -> the vector actually stored in Qdrant."""

    vectors, offset = {}, None

    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=retriever.Filter(must=[retriever.FieldCondition(
                key="document_id",
                match=retriever.MatchValue(value=document_id),
            )]),
            limit=50, offset=offset,
            with_payload=["chunk_index"], with_vectors=True,
        )

        for point in points:
            vectors[point.payload["chunk_index"]] = point.vector

        if offset is None:
            return vectors


def rank_all(query: list[float], vectors: dict) -> list[int]:
    """Every chunk index, best cosine similarity first."""

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        return dot / (math.sqrt(sum(x * x for x in a)) *
                      math.sqrt(sum(y * y for y in b)))

    return sorted(vectors, key=lambda i: (-cosine(query, vectors[i]), i))


# ---------------- STEP 1: RANK ALL CHUNKS ----------------

def coverage_fraction(span, occurrences) -> float:
    """Largest share of any accepted passage inside the chunk (diagnostic only)."""

    return max(
        max(0, min(span[1], end) - max(span[0], start)) / (end - start)
        for start, end in occurrences
    )


def analyse_ranking(data: dict, rankings: list[list[int]], depths: list[int]) -> dict:
    """Where is the evidence that the base depth misses?"""

    missing = []
    gain_possible = {depth: 0.0 for depth in depths}
    answerable = sum(1 for e in data["evidence"] if e)

    for number, (ranking, evidence) in enumerate(
        zip(rankings, data["evidence"]), start=1
    ):
        for index, occurrences in enumerate(evidence):
            full = [
                rank for rank, chunk in enumerate(ranking, start=1)
                if index in covered_evidence(data["spans"][chunk], evidence)
            ]
            best = full[0] if full else None

            if best is not None and best <= BASE_DEPTH:
                continue

            partial = [
                {"chunk": chunk, "vector_rank": rank,
                 "share": round(coverage_fraction(data["spans"][chunk], occurrences), 2)}
                for rank, chunk in enumerate(ranking[:max(depths)], start=1)
                if 0 < coverage_fraction(data["spans"][chunk], occurrences) < 1
            ]
            missing.append({
                "question_number": number,
                "question": data["gold"][number - 1]["question"],
                "evidence_item": index + 1,
                "best_full_rank": best,
                "best_full_chunk": ranking[best - 1] if best else None,
                "partial_matches_in_pool": partial,
            })

            for depth in depths:
                if best is not None and best <= depth:
                    gain_possible[depth] += 1 / len(evidence) / answerable

    return {
        "missing_at_base_depth": missing,
        # Upper bound: assumes the reranker puts every recovered chunk in top-N.
        "max_recall_gain": {str(d): round(g, 4) for d, g in gain_possible.items()},
    }


def run_rank(args, data, folder, vectors) -> int:
    client = get_qdrant_client()
    stored = stored_vectors(client, args.collection, data["document_id"])
    rankings, mismatches = [], []

    for number, item in enumerate(data["gold"], start=1):
        question = item["question"]
        ranking = rank_all(vectors[question], stored)
        live = retrieve(question, vectors[question], BASE_DEPTH, data["document_id"])

        if [c["chunk_index"] for c in live] != ranking[:BASE_DEPTH]:
            mismatches.append(number)

        rankings.append(ranking)

    report = analyse_ranking(data, rankings, args.depths)
    report["local_vs_qdrant_top5_mismatches"] = mismatches
    best_gain = max(report["max_recall_gain"].values())
    report["worth_reranking"] = best_gain >= args.min_gain
    run_eval.write_json(folder / "ranking.json", report)

    print(f"\nEvidence missing from the top {BASE_DEPTH}:")

    for m in report["missing_at_base_depth"]:
        print(f"  Q{m['question_number']} evidence {m['evidence_item']}: "
              f"best rank {m['best_full_rank']} of {len(stored)}")

    print(f"\nLargest possible Recall@3 gain by depth: {report['max_recall_gain']}")
    print(f"Local vs Qdrant top-5 mismatches: {mismatches or 'none'}")
    print("Worth reranking." if report["worth_reranking"] else
          f"NOT worth reranking: the possible gain is below {args.min_gain:.0%}.")

    return 0


# ---------------- STEP 2: COMPARE DEPTHS ----------------

def rerank_all(question, candidates, delay, sleep=time.sleep) -> list[dict]:
    """One rerank call for every candidate, with bounded 429 retries."""

    for attempt in range(4):
        sleep(delay)

        try:
            return rerank_chunks(
                question, candidates, top_n=len(candidates), min_score=0.0
            )
        except Exception as error:
            if getattr(error, "status_code", None) != 429 or attempt == 3:
                raise

            print("  Cohere rate limit, waiting 60s ...")
            sleep(60)


def derive(reranked: list[dict], candidates: list[dict]) -> list[dict]:
    """The rerank order restricted to a shallower candidate pool."""

    pool = {c["chunk_index"] for c in candidates}

    return [c for c in reranked if c["chunk_index"] in pool]


def materially_different(derived: list[dict], independent: list[dict]) -> bool:
    scores = {c["chunk_index"]: c["rerank_score"] for c in independent}

    if set(scores) != {c["chunk_index"] for c in derived}:
        return True

    if any(abs(c["rerank_score"] - scores[c["chunk_index"]]) > SCORE_TOLERANCE
           for c in derived):
        return True

    def kept(chunks):
        return [c["chunk_index"] for c in run_eval.production_view(chunks)]

    return kept(derived) != kept(independent)


def verification_sample(data: dict, ranking: dict, size: int) -> list[int]:
    """Questions with missing evidence first, then an even spread."""

    total = len(data["gold"])

    if size == 0:
        return list(range(1, total + 1))

    chosen = [m["question_number"] for m in ranking["missing_at_base_depth"]]
    chosen += [1 + round(i * (total - 1) / max(size - 1, 1)) for i in range(size)]
    chosen += range(1, total + 1)

    return list(dict.fromkeys(chosen))[:size]


def collect(args, data, folder, vectors, ranking) -> dict:
    """All rerank calls. Every result is saved, so a rerun repeats none."""

    path = folder / ".rerank_cache.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    deepest, shallow = max(args.depths), sorted(args.depths)[:-1]
    errors, pools = {}, {}

    def scores(number, depth, candidates):
        key = f"{number}:{depth}"

        if key not in cache:
            question = data["gold"][number - 1]["question"]
            cache[key] = rerank_all(question, candidates, args.delay)
            save_cache(path, cache)

        return cache[key]

    for number, item in enumerate(data["gold"], start=1):
        question = item["question"]

        try:
            candidates = retrieve(
                question, vectors[question], deepest, data["document_id"]
            )

            for depth in shallow:
                direct = retrieve(
                    question, vectors[question], depth, data["document_id"]
                )

                if ([c["chunk_index"] for c in direct]
                        != [c["chunk_index"] for c in candidates[:depth]]):
                    raise ValueError(f"Top {depth} is not a prefix of top {deepest}.")

            scores(number, deepest, candidates)
            pools[number] = candidates
            print(f"  Q{number} reranked")
        except Exception as error:
            errors[number] = f"{type(error).__name__}: {error}"[:300]
            print(f"  Q{number} ERROR: {errors[number]}")

    # Is one deep call equivalent to separate shallow calls?
    baseline = {}

    if args.baseline_cache.exists():
        baseline = json.loads(
            args.baseline_cache.read_text(encoding="utf-8")
        )["questions"]

    checked, differences = [], []

    def check(number, depth, independent):
        derived = derive(cache[f"{number}:{deepest}"], pools[number][:depth])
        checked.append([number, depth])

        if materially_different(derived, independent):
            differences.append([number, depth])

    for number in pools:
        entry = baseline.get(data["gold"][number - 1]["question"])

        if entry and BASE_DEPTH in shallow:
            check(number, BASE_DEPTH, entry["reranked"])  # free: saved calls

    for number in verification_sample(data, ranking, args.verify_questions):
        if number not in pools:
            continue

        for depth in shallow:
            if depth == BASE_DEPTH and baseline:
                continue

            try:
                check(number, depth, scores(number, depth, pools[number][:depth]))
            except Exception as error:
                errors[number] = f"{type(error).__name__}: {error}"[:300]

    independent = bool(differences)

    if independent:
        print("Derived results differ: reranking every depth separately.")

        for number in list(pools):
            for depth in shallow:
                try:
                    scores(number, depth, pools[number][:depth])
                except Exception as error:
                    errors[number] = f"{type(error).__name__}: {error}"[:300]

    per_depth = {
        number: {
            depth: (
                cache[f"{number}:{depth}"] if depth == deepest or independent
                else derive(cache[f"{number}:{deepest}"], candidates[:depth])
            )
            for depth in args.depths
        }
        for number, candidates in pools.items() if number not in errors
    }

    return {
        "pools": pools,
        "per_depth": per_depth,
        "errors": errors,
        "equivalence": {
            "method": "independent calls" if independent else "derived from one call",
            "checks": len(checked),
            "differences": differences,
        },
    }


def evaluate_depth(data: dict, collected: dict, depth: int) -> dict:
    """Metrics for one depth, over the same questions as every other depth."""

    rows = {}

    for number, by_depth in collected["per_depth"].items():
        item = data["gold"][number - 1]
        evidence = data["evidence"][number - 1]
        kept = run_eval.production_view(by_depth[depth])
        row = {
            "category": item.get("category", "uncategorised"),
            "expect_no_answer": item.get("expect_no_answer", False),
            "chunks_kept": len(kept),
        }

        if evidence:
            def relevance(chunks):
                return [covered_evidence(data["spans"][c["chunk_index"]], evidence)
                        for c in chunks]

            candidates = collected["pools"][number][:depth]
            row["candidate_recall"] = ranking_metrics(
                relevance(candidates), len(evidence), (depth,)
            )[f"recall@{depth}"]
            row.update(ranking_metrics(
                relevance(kept), len(evidence), run_eval.PRODUCTION_KS
            ))

        rows[number] = row

    return rows


def summarise_rows(rows: dict) -> dict:
    answerable = [r for r in rows.values() if not r["expect_no_answer"]]
    other = [r for r in rows.values() if r["expect_no_answer"]]
    names = ("recall@3", "recall@1", "hit@3", "hit@1", "mrr", "candidate_recall")
    summary = {n: mean([r[n] for r in answerable]) for n in names}
    summary["answerable"] = len(answerable)
    summary["false_refusals"] = sum(r["chunks_kept"] == 0 for r in answerable)
    summary["correct_refusals"] = sum(r["chunks_kept"] == 0 for r in other)
    summary["unanswerable"] = len(other)

    return summary


def decide(rows_by_depth: dict, min_gain: float, max_losses: int) -> dict:
    """Smallest depth with a clear Recall@3 gain and no significant regression."""

    base_rows = rows_by_depth[BASE_DEPTH]
    base = summarise_rows(base_rows)
    comparisons, selected = {}, BASE_DEPTH

    for depth in sorted(d for d in rows_by_depth if d != BASE_DEPTH):
        rows = rows_by_depth[depth]
        summary = summarise_rows(rows)
        changes = {
            number: round(rows[number]["recall@3"] - base_rows[number]["recall@3"], 3)
            for number, row in rows.items() if "recall@3" in row
        }
        gains = {n: c for n, c in changes.items() if c > 0}
        losses = {n: c for n, c in changes.items() if c < 0}
        gain = (summary["recall@3"] or 0) - (base["recall@3"] or 0)
        failed = []

        if gain < min_gain - 1e-9:
            failed.append("Recall@3 gain too small")
        if len(losses) > max_losses:
            failed.append("too many questions got worse")
        if summary["false_refusals"] > base["false_refusals"]:
            failed.append("more false refusals")
        if base["correct_refusals"] - summary["correct_refusals"] > 1:
            failed.append("lost more than one correct refusal")

        comparisons[depth] = {
            "recall@3_gain": round(gain, 4),
            "gains": gains,
            "losses": losses,
            "failed_rules": failed,
        }

        if not failed and selected == BASE_DEPTH:
            selected = depth

    return {"selected_depth": selected, "comparisons": comparisons}


def diagnostics(data: dict, collected: dict) -> list[dict]:
    """Per candidate detail. Chunk numbers and pages only, no document text."""

    deepest = max(collected["per_depth"][next(iter(collected["per_depth"]))])
    output = []

    for number, by_depth in collected["per_depth"].items():
        evidence = data["evidence"][number - 1]
        order = [c["chunk_index"] for c in by_depth[deepest]]
        scores = {c["chunk_index"]: c["rerank_score"] for c in by_depth[deepest]}
        selected = {
            depth: {c["chunk_index"] for c in run_eval.production_view(chunks)}
            for depth, chunks in by_depth.items()
        }
        candidates = []

        for rank, chunk in enumerate(collected["pools"][number], start=1):
            index = chunk["chunk_index"]
            span = data["spans"][index]
            candidates.append({
                "chunk": index,
                "page": data["pages"][index],
                "vector_rank": rank,
                "vector_score": chunk["score"],
                "rerank_rank": order.index(index) + 1,
                "rerank_score": scores[index],
                "evidence_matched": sorted(
                    i + 1 for i in covered_evidence(span, evidence)
                ),
                "evidence_share": [
                    round(coverage_fraction(span, occurrences), 2)
                    for occurrences in evidence
                ],
                "selected_at_depths": [
                    d for d, chosen in selected.items() if index in chosen
                ],
            })

        output.append({
            "question_number": number,
            "question": data["gold"][number - 1]["question"],
            "evidence_items": len(evidence),
            "candidates": candidates,
        })

    return output


def report_markdown(by_depth: dict, decision: dict, collected: dict, rules) -> str:
    def pct(value):
        return "n/a" if value is None else f"{value * 100:.2f}%"

    summaries = {d: summarise_rows(rows) for d, rows in by_depth.items()}
    eq = collected["equivalence"]
    lines = [
        "# Candidate depth experiment",
        "",
        "Quality only. No latency was measured, so nothing here supports a "
        "speed claim.",
        "",
        "**This dataset is now used for tuning.** Validate the selected depth on "
        "new, unseen questions before reporting it as an improvement.",
        "",
        f"Rerank scores: {eq['method']} ({eq['checks']} equivalence checks, "
        f"{len(eq['differences'])} differences). Errors: "
        f"{len(collected['errors'])} (those questions are left out of every depth).",
        "",
        "| Depth | Recall@3 | Candidate recall | Recall@1 | Hit@1 | Hit@3 | MRR "
        "| False refusals | Correct refusals |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for depth, s in summaries.items():
        lines.append(
            f"| {depth} | {pct(s['recall@3'])} | {pct(s['candidate_recall'])} "
            f"| {pct(s['recall@1'])} | {pct(s['hit@1'])} | {pct(s['hit@3'])} "
            f"| {s['mrr']:.3f} | {s['false_refusals']}/{s['answerable']} "
            f"| {s['correct_refusals']}/{s['unanswerable']} |"
        )

    lines += ["", "## Recall@3 by category", "",
              "| Category | " + " | ".join(map(str, by_depth)) + " |",
              "|---|" + "---|" * len(by_depth)]
    first = next(iter(by_depth.values()))

    for category in dict.fromkeys(
        r["category"] for r in first.values() if not r["expect_no_answer"]
    ):
        cells = [
            pct(mean([r["recall@3"] for r in rows.values()
                      if r["category"] == category and "recall@3" in r]))
            for rows in by_depth.values()
        ]
        lines.append(f"| {category} | " + " | ".join(cells) + " |")

    lines += ["", "## Changes against depth 5", ""]

    for depth, c in decision["comparisons"].items():
        def listed(changes):
            return ", ".join(f"Q{n} ({v:+.2f})" for n, v in changes.items()) or "none"

        lines += [
            f"**Depth {depth}:** Recall@3 {c['recall@3_gain'] * 100:+.2f} points. "
            f"Gained: {listed(c['gains'])}. Lost: {listed(c['losses'])}. "
            f"Rules failed: {', '.join(c['failed_rules']) or 'none'}.",
            "",
        ]

    lines += [
        "## Decision",
        "",
        f"Rules fixed before the run: Recall@3 gain of at least "
        f"{rules.min_gain * 100:.0f} points, at most {rules.max_losses} question(s) "
        "worse, no new false refusals, at most one correct refusal lost.",
        "",
        f"**Selected depth: {decision['selected_depth']}**",
    ]

    return "\n".join(lines) + "\n"


def run_compare(args, data, folder, vectors) -> int:
    ranking_path = folder / "ranking.json"

    if not ranking_path.exists():
        sys.exit("Run the 'rank' step first.")

    ranking = json.loads(ranking_path.read_text(encoding="utf-8"))

    if not ranking["worth_reranking"] and not args.force:
        sys.exit("Step 1 found too little to gain. Use --force to rerank anyway.")

    collected = collect(args, data, folder, vectors, ranking)

    if not collected["per_depth"]:
        sys.exit("No question completed.")

    by_depth = {d: evaluate_depth(data, collected, d) for d in args.depths}
    decision = decide(by_depth, args.min_gain, args.max_losses)

    run_eval.write_json(folder / "summary.json", {
        "summaries": {d: summarise_rows(r) for d, r in by_depth.items()},
        "decision": decision,
        "equivalence": collected["equivalence"],
        "errors": collected["errors"],
    })
    run_eval.write_json(folder / "diagnostics.json", diagnostics(data, collected))
    report = report_markdown(by_depth, decision, collected, args)
    (folder / "results.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    return 1 if collected["errors"] else 0


# ---------------- COMMAND LINE ----------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval depths.")
    parser.add_argument("step", choices=["rank", "compare"])
    parser.add_argument("--document", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--name", required=True, help="experiment folder name")
    parser.add_argument("--experiments-dir",
                        default=str(run_eval.EVAL_DIR / "brain_tumor" / "experiments"))
    parser.add_argument("--baseline-cache", type=Path,
                        default=run_eval.EVAL_DIR / "brain_tumor" / ".eval_cache.json")
    parser.add_argument("--collection", default=run_eval.EVAL_COLLECTION)
    parser.add_argument("--depths", default="5,10,15")
    parser.add_argument("--verify-questions", type=int, default=8,
                        help="questions rechecked with separate calls (0 = all)")
    parser.add_argument("--delay", type=float, default=8.0,
                        help="seconds before each rerank call")
    parser.add_argument("--min-gain", type=float, default=0.05,
                        help="smallest meaningful Recall@3 gain (0.05 = 5 points)")
    parser.add_argument("--max-losses", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    args.depths = sorted({int(d) for d in args.depths.split(",")})

    if args.depths[0] != BASE_DEPTH or len(args.depths) < 2:
        parser.error("--depths must start at 5 and include a deeper value")

    data = load_data(args)
    folder = Path(args.experiments_dir) / args.name
    prepare_folder(folder, experiment_config(data, args.depths))

    with run_eval.evaluation_collection(args.collection):
        try:
            verify_ingestion(get_qdrant_client(), args.collection,
                             data["document_id"], data["chunks"])
        except Exception as error:
            sys.exit(f"Document check failed: {error}")

        vectors = question_vectors(
            data["gold"],
            Path(args.experiments_dir) / ".question_embeddings.json",
        )
        step = run_rank if args.step == "rank" else run_compare

        return step(args, data, folder, vectors)


if __name__ == "__main__":
    sys.exit(main())
