import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts import run_eval
from src.eval_utils import (
    chunk_spans,
    covered_evidence,
    evidence_spans,
    percentile,
    ranking_metrics,
    reciprocal_rank,
    recall_at_k,
    hit_at_k,
    keywords_present,
)
from src.reranker import rerank_chunks
from src.text_chunker import chunk_text

FIRST = "Booth's algorithm multiplies signed binary numbers."
SECOND = "Restoring division adds the divisor back when negative."
DOCUMENT = f"{FIRST}\n\n{SECOND}"
CHUNKS = [FIRST, SECOND]


# ---------------- METRICS ----------------

def test_no_relevant_chunk_scores_zero():
    metrics = ranking_metrics([set(), set(), set()], 1, (1, 3))

    assert set(metrics.values()) == {0.0}


def test_empty_ranking_scores_zero():
    assert hit_at_k([], 3) == 0
    assert recall_at_k([], 3, 2) == 0
    assert reciprocal_rank([]) == 0


def test_multiple_passages_give_partial_then_full_recall():
    relevance = [set(), {0}, set(), {1}]

    assert hit_at_k(relevance, 3) == 1
    assert recall_at_k(relevance, 3, 2) == 0.5
    assert recall_at_k(relevance, 4, 2) == 1
    assert reciprocal_rank(relevance) == 0.5


def test_same_passage_in_two_chunks_is_not_counted_twice():
    assert recall_at_k([{0}, {0}], 2, 2) == 0.5


def test_recall_requires_evidence():
    with pytest.raises(ValueError):
        recall_at_k([set()], 1, 0)


def test_percentile_interpolates():
    assert percentile([], 50) is None
    assert percentile([2.0], 95) == 2.0
    assert percentile([4, 1, 3, 2], 50) == 2.5


# ---------------- EVIDENCE MATCHING ----------------

def test_small_partial_overlap_is_not_relevant():
    evidence = [[(100, 200)]]

    assert covered_evidence((0, 120), evidence) == set()      # 20% of passage
    assert covered_evidence((0, 180), evidence) == set()      # 80%
    assert covered_evidence((0, 199), evidence) == set()      # answer cut off
    assert covered_evidence((0, 200), evidence) == {0}
    assert covered_evidence((100, 200), evidence) == {0}
    assert covered_evidence((300, 400), evidence) == set()    # no overlap


def test_large_chunk_overlap_share_does_not_matter():
    # The whole small chunk is inside the passage, but holds only 10% of it.
    assert covered_evidence((100, 110), [[(100, 200)]]) == set()


def test_evidence_ignores_case_and_line_breaks():
    spans = evidence_spans(
        "Alpha   beta gamma\ndelta epsilon.", ["beta GAMMA delta epsilon"]
    )

    assert len(spans[0]) == 1


def test_evidence_rejects_missing_or_tiny_passages():
    with pytest.raises(ValueError, match="not found"):
        evidence_spans(DOCUMENT, ["This sentence is not in the document."])

    with pytest.raises(ValueError, match="shorter"):
        evidence_spans(DOCUMENT, ["signed"])


@pytest.mark.parametrize("size,overlap", [(1000, 200), (120, 30), (60, 10)])
def test_chunk_spans_work_for_other_chunk_sizes(size, overlap):
    text = " ".join(f"word{i}\n" for i in range(200))
    chunks = chunk_text(text, size, overlap)

    assert len(chunk_spans(text, chunks)) == len(chunks)


# ---------------- RUNNER ----------------

def make_chunk(index, score=None):
    chunk = {"text": CHUNKS[index], "chunk_index": index,
             "document_name": "d.txt", "document_id": "d", "score": 0.5}

    if score is not None:
        chunk["rerank_score"] = score

    return chunk


def evaluate(item, **kwargs):
    return run_eval.evaluate_question(
        item, "d", DOCUMENT, CHUNKS, chunk_spans(DOCUMENT, CHUNKS), **kwargs
    )


ITEM = {"question": "restoring?", "evidence": [SECOND]}
CACHED = {"retrieved": [make_chunk(0), make_chunk(1)],
          "reranked": [make_chunk(1, 0.9), make_chunk(0, 0.05)]}


def test_compares_views_at_the_same_k_without_api_calls():
    with patch("src.retriever.retrieve_chunks") as retrieve, \
         patch("scripts.run_eval.rerank_chunks") as rerank:
        result, entry = evaluate(ITEM, cached=CACHED, rescore=True)

    retrieve.assert_not_called()
    rerank.assert_not_called()
    assert entry is None
    assert result["timings"] == {}                  # cache never gives latency
    assert result["vector"].keys() == result["reranked"].keys()
    assert result["vector"]["hit@1"] == 0
    assert result["reranked"]["hit@1"] == 1
    assert result["chunks_kept"] == 1               # 0.05 is below the cutoff


def test_production_view_matches_the_app_rerank_call():
    scores = [0.9, 0.5, 0.3, 0.2, 0.05]
    chunks = [{"text": str(i)} for i in range(5)]

    def fake_rerank(model, query, documents, top_n):
        return SimpleNamespace(results=[
            SimpleNamespace(index=i, relevance_score=s)
            for i, s in enumerate(scores[:top_n])
        ])

    with patch("src.reranker.get_cohere_client") as client:
        client.return_value.rerank.side_effect = fake_rerank
        app = rerank_chunks("q", chunks, top_n=3, min_score=0.1)
        full = rerank_chunks("q", chunks, top_n=5, min_score=0.0)

    assert run_eval.production_view(full) == app


def test_failure_is_recorded_with_its_stage():
    with patch("src.retriever.retrieve_chunks", side_effect=RuntimeError("503")):
        result, entry = evaluate(ITEM)

    assert result["status"] == "error"
    assert result["error_stage"] == "retrieval"
    assert entry is None


def test_generation_failure_keeps_retrieval_metrics():
    with patch("src.generator.generate_answer_with_usage",
               side_effect=RuntimeError("busy")):
        result, _ = evaluate(ITEM, cached=CACHED, rescore=True, generate=True)

    assert result["error_stage"] == "generation"
    assert result["reranked"]["mrr"] == 1


def test_bad_label_fails_before_any_api_call():
    item = {"question": "q", "evidence": ["Not present anywhere in the text."]}

    with patch("src.retriever.retrieve_chunks") as retrieve:
        result, _ = evaluate(item)

    retrieve.assert_not_called()
    assert result["error_stage"] == "labels"


def test_stale_stored_chunks_are_rejected():
    stale = make_chunk(0)
    stale["text"] = "old text"

    with patch("src.retriever.retrieve_chunks", return_value=[stale]):
        result, _ = evaluate(ITEM)

    assert "differ" in result["error"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_one_failed_question_does_not_stop_the_run(tmp_path, newline):
    document = tmp_path / "d.txt"
    # Explicit bytes, so both line endings are tested on every OS.
    document.write_bytes(DOCUMENT.replace("\n", newline).encode("utf-8"))
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([
        {"question": "fails", "evidence": [FIRST]},
        {"question": "works", "evidence": [SECOND]},
    ]), encoding="utf-8")

    # The short test document is a single chunk when chunked by the runner.
    stored = {**make_chunk(0), "text": DOCUMENT}

    def fake_retrieve(query, top_k, document_id):
        if query == "fails":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return [stored]

    args = ["--document", str(document), "--gold", str(gold),
            "--output-dir", str(tmp_path), "--delay", "0"]

    with patch("scripts.run_eval.store_chunks"), \
         patch("scripts.run_eval.get_qdrant_client"), \
         patch("scripts.run_eval.verify_ingestion"), \
         patch("src.retriever.retrieve_chunks", side_effect=fake_retrieve), \
         patch("scripts.run_eval.rerank_chunks",
               return_value=[{**stored, "rerank_score": 0.9}]):
        exit_code = run_eval.main(args)

    saved = json.loads((tmp_path / "results.json").read_text())
    latency = (tmp_path / "latency.json").read_text()

    assert exit_code == 1
    assert saved["summary"]["errors"] == 1
    assert saved["summary"]["scored_answerable"] == 1   # error is not a "miss"
    assert saved["summary"]["reranked"]["mrr"] == 1
    assert "timings" not in saved["results"][1]

    # Re-scoring uses the cache and leaves the latency file alone.
    run_eval.main(args + ["--rescore"])

    assert (tmp_path / "latency.json").read_text() == latency
    assert (tmp_path / "results_rescored.json").exists()


def test_live_generation_records_each_stage_and_the_model():
    response = SimpleNamespace(
        text="Answer [1].", model_version="backup-model", usage_metadata=None
    )

    with patch("src.retriever.generate_embedding", return_value=[0.1]) as embed, \
         patch("src.retriever.get_qdrant_client") as qdrant, \
         patch("scripts.run_eval.rerank_chunks",
               return_value=[make_chunk(1, 0.9)]), \
         patch("src.generator._generate_with_retry", return_value=response):
        qdrant.return_value.query_points.return_value.points = [
            SimpleNamespace(payload=make_chunk(1), score=0.5)
        ]
        result, entry = evaluate(ITEM, generate=True)

        assert run_eval.retriever.generate_embedding is embed   # wrapper removed

    assert result["status"] == "ok"
    assert result["model"] == "backup-model"
    assert set(result["timings"]) == set(run_eval.STAGES)
    assert entry is not None and "timings" not in entry


# ---------------- LINE ENDINGS ----------------

def test_lf_and_crlf_files_give_identical_chunks_and_fingerprints(tmp_path):
    # Many short lines and several chunks, so extra "\r" would move boundaries.
    original = "\n".join(
        f"Line {i}: notes on computer arithmetic." for i in range(200)
    )
    lf = tmp_path / "lf.txt"
    crlf = tmp_path / "crlf.txt"
    lf.write_bytes(original.encode("utf-8"))
    crlf.write_bytes(original.replace("\n", "\r\n").encode("utf-8"))

    lf_text = run_eval.load_document_text(lf)
    crlf_text = run_eval.load_document_text(crlf)
    lf_chunks = chunk_text(lf_text, run_eval.CHUNK_SIZE, run_eval.CHUNK_OVERLAP)
    crlf_chunks = chunk_text(crlf_text, run_eval.CHUNK_SIZE, run_eval.CHUNK_OVERLAP)

    assert len(lf_chunks) > 1
    assert crlf_chunks == lf_chunks
    assert run_eval.fingerprint(crlf_text) == run_eval.fingerprint(lf_text)


# ---------------- SEPARATE COLLECTION ----------------

def test_evaluation_uses_its_own_collection_and_restores_the_app_one():
    fake = MagicMock()
    fake.query_points.return_value.points = []
    fake.collection_exists.return_value = False

    with patch("src.vector_store.get_qdrant_client", return_value=fake), \
         patch("src.retriever.get_qdrant_client", return_value=fake), \
         patch("scripts.run_eval.get_qdrant_client", return_value=fake), \
         patch("src.retriever.generate_embedding", return_value=[0.1]), \
         patch("src.vector_store.generate_embeddings", return_value=[[0.1]]):
        with run_eval.evaluation_collection("mini_rag_eval"):
            run_eval.ensure_collection("mini_rag_eval")
            run_eval.store_chunks(["a"], "d.txt")
            run_eval.retriever.retrieve_chunks("q")
            run_eval.delete_document("d")

    names = {
        c.kwargs["collection_name"] for c in fake.method_calls
        if "collection_name" in c.kwargs
    }

    assert names == {"mini_rag_eval"}
    assert run_eval.vector_store.COLLECTION_NAME == "mini_rag_documents"
    assert run_eval.retriever.COLLECTION_NAME == "mini_rag_documents"


def test_app_collection_is_refused():
    with pytest.raises(ValueError):
        with run_eval.evaluation_collection("mini_rag_documents"):
            pass

    with pytest.raises(SystemExit):
        run_eval.main(["--collection", "mini_rag_documents"])


# ---------------- CATEGORIES AND ALTERNATIVE EVIDENCE ----------------

def test_any_alternative_passage_satisfies_an_evidence_item():
    evidence = evidence_spans(DOCUMENT, [[FIRST, SECOND]])

    assert covered_evidence((0, len(FIRST)), evidence) == {0}
    assert len(evidence) == 1


def test_metrics_and_refusals_are_reported_per_category():
    perfect = {"hit@1": 1.0, "mrr": 1.0}
    missed = {"hit@1": 0.0, "mrr": 0.0}

    def result(category, metrics=None, kept=1, status="ok"):
        r = {"category": category, "status": status, "chunks_kept": kept,
             "expect_no_answer": metrics is None}
        if metrics:
            r.update(vector=metrics, reranked=metrics, production=metrics)
        return r

    summary = run_eval.summarize([
        result("direct", perfect),
        result("paraphrased", missed, kept=0),
        result("unanswerable", kept=0),
        result("unanswerable", kept=2),
    ])
    groups = summary["by_category"]

    assert summary["success_rate"] == 1
    assert groups["direct"]["reranked"]["hit@1"] == 1
    assert groups["paraphrased"]["reranked"]["hit@1"] == 0
    assert groups["paraphrased"]["false_refusals"] == [1, 1]
    assert groups["unanswerable"]["correct_refusals"] == [1, 2]


# ---------------- ANSWER KEYWORDS ----------------

def test_keywords_match_whole_words_unless_marked_as_prefix():
    assert not keywords_present("The weight is often updated.", ["eight"])
    assert not keywords_present("It was 0.15 of the total.", ["15"])
    assert not keywords_present("See source [8].", ["8"])
    assert keywords_present("It shows **overfitting**.", ["overfit*"])
    assert keywords_present("Below 60%.", ["60"])


def test_keywords_need_every_part_but_accept_alternatives():
    two_parts = [["60", "0.6"], ["four classes", "one of the four"]]

    assert not keywords_present("It warns below 60% [1].", two_parts)
    assert keywords_present(
        "Below 0.6 it warns, yet it still picks one of the four.", two_parts
    )
