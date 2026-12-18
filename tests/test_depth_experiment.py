"""Depth experiment tests with fake Gemini, Qdrant and Cohere. No quota used."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import run_depth_experiment as exp
from src import retriever

# Twelve paragraphs, each long enough to become its own chunk.
PARAGRAPHS = [f"Topic {i:02d} fact: " + f"detail{i:02d} " * 95 for i in range(12)]
PASSAGE = "Topic {:02d} fact: detail{:02d} detail{:02d}"


class World:
    """Vector search ranks chunks in order 0..11; rerank favours `liked`."""

    def __init__(self, liked, chunks):
        self.liked = liked
        self.chunks = chunks
        self.embed_calls = 0
        self.rerank_calls = []
        self.fail_question = None
        self.pool_dependent = False

    def embed(self, text, *args):
        self.embed_calls += 1
        return [1.0, 0.0]

    def point(self, index, **extra):
        return SimpleNamespace(
            payload={"chunk_index": index, "text": self.chunks[index],
                     "document_name": "d.txt", "document_id": "d"}, **extra)

    def query_points(self, limit, **kwargs):
        return SimpleNamespace(points=[
            self.point(i, score=1 - i / 100)
            for i in range(min(limit, len(self.chunks)))
        ])

    def scroll(self, with_vectors=False, **kwargs):
        return [
            self.point(i, vector=[1.0, i / 10]) for i in range(len(self.chunks))
        ], None

    def rerank(self, question, candidates, top_n, min_score):
        if question == self.fail_question:
            raise RuntimeError("boom")

        self.rerank_calls.append((question, len(candidates)))
        out = []

        for chunk in candidates:
            score = self.liked.get((question, chunk["chunk_index"]), 0.01)

            if self.pool_dependent and score > 0.1:
                score -= len(candidates) / 100

            out.append({**chunk, "rerank_score": score})

        return sorted(out, key=lambda c: -c["rerank_score"])


@pytest.fixture
def setup(tmp_path):
    document = tmp_path / "d.txt"
    document.write_text("\n".join(PARAGRAPHS), encoding="utf-8")
    text = exp.run_eval.load_document_text(document)
    chunks = exp.chunk_text(text, 1000, 200)
    spans = exp.chunk_spans(text, chunks)

    def chunk_of(paragraph):
        evidence = exp.evidence_spans(text, [PASSAGE.format(*[paragraph] * 3)])
        return next(i for i, s in enumerate(spans)
                    if exp.covered_evidence(s, evidence))

    def passage(p):
        return PASSAGE.format(p, p, p)

    gold = [
        {"question": "shallow", "evidence": [passage(0)]},
        {"question": "deep", "evidence": [passage(6)]},
        {"question": "two", "evidence": [passage(1), passage(8)]},
        {"question": "none", "expect_no_answer": True},
    ]
    (tmp_path / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    liked = {("shallow", chunk_of(0)): 0.9, ("deep", chunk_of(6)): 0.9,
             ("two", chunk_of(1)): 0.9, ("two", chunk_of(8)): 0.8}
    world = World(liked, chunks)

    def run(step, *extra):
        with patch("src.retriever.generate_embedding", world.embed), \
             patch("src.retriever.get_qdrant_client", return_value=world), \
             patch("scripts.run_depth_experiment.get_qdrant_client",
                   return_value=world), \
             patch("scripts.run_depth_experiment.verify_ingestion"), \
             patch("scripts.run_depth_experiment.rerank_chunks", world.rerank):
            return exp.main([
                step, "--document", str(document),
                "--gold", str(tmp_path / "gold.json"), "--name", "t",
                "--experiments-dir", str(tmp_path / "experiments"),
                "--baseline-cache", str(tmp_path / "none.json"),
                "--delay", "0", "--verify-questions", "2", *extra,
            ])

    folder = tmp_path / "experiments" / "t"

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    return SimpleNamespace(world=world, run=run, read=read, chunks=chunks,
                           tmp=tmp_path, chunk_of=chunk_of)


def test_rank_step_finds_missing_evidence_without_reranking(setup):
    setup.run("rank")
    report = setup.read("ranking.json")
    missing = {(m["question_number"], m["evidence_item"]): m["best_full_rank"]
               for m in report["missing_at_base_depth"]}

    assert missing == {(2, 1): setup.chunk_of(6) + 1, (3, 2): setup.chunk_of(8) + 1}
    assert report["local_vs_qdrant_top5_mismatches"] == []
    assert report["worth_reranking"]
    assert setup.world.rerank_calls == []


def test_compare_counts_partial_gains_and_selects_smallest_depth(setup):
    setup.run("rank")
    setup.run("compare")
    summary = setup.read("summary.json")
    ten = summary["decision"]["comparisons"]["10"]

    assert ten["gains"] == {"2": 1.0, "3": 0.5}
    assert ten["losses"] == {}
    assert summary["decision"]["selected_depth"] == 10
    assert summary["equivalence"]["method"] == "derived from one call"
    assert summary["summaries"]["5"]["candidate_recall"] == pytest.approx(0.5)
    deep = setup.read("diagnostics.json")[1]["candidates"]
    assert len(deep) == len(setup.chunks[:15])
    assert deep[setup.chunk_of(6)]["selected_at_depths"] == [10, 15]
    assert "text" not in deep[0]


def test_embeddings_and_rerank_calls_are_never_repeated(setup):
    setup.run("rank")
    setup.run("compare")
    calls = (setup.world.embed_calls, len(setup.world.rerank_calls))
    setup.run("compare")

    assert calls[0] == 4                       # one per question, both steps
    assert (setup.world.embed_calls, len(setup.world.rerank_calls)) == calls


def test_pool_dependent_scores_trigger_independent_calls(setup):
    setup.world.pool_dependent = True
    setup.run("rank")
    setup.run("compare")
    summary = setup.read("summary.json")

    assert summary["equivalence"]["method"] == "independent calls"
    assert summary["equivalence"]["differences"]
    for question in ("shallow", "deep", "two", "none"):
        sizes = {n for q, n in setup.world.rerank_calls if q == question}
        assert sizes == {5, 10, len(setup.chunks[:15])}


def test_failed_question_is_left_out_of_every_depth(setup):
    setup.world.fail_question = "deep"
    setup.run("rank")

    assert setup.run("compare") == 1
    summary = setup.read("summary.json")
    assert list(summary["errors"]) == ["2"]
    assert {s["answerable"] for s in summary["summaries"].values()} == {2}


def test_different_settings_cannot_reuse_a_folder(setup):
    setup.run("rank")

    with pytest.raises(SystemExit, match="different experiment"):
        setup.run("rank", "--depths", "5,10")


def test_app_settings_are_restored(setup):
    original = retriever.generate_embedding
    setup.run("rank")

    assert retriever.generate_embedding is original
    assert retriever.COLLECTION_NAME == "mini_rag_documents"
    assert retriever.retrieve_chunks.__defaults__[0] == 5


def rows(recalls, kept=3):
    return {n: {"category": "c", "expect_no_answer": False, "chunks_kept": kept,
                "candidate_recall": r, "recall@3": r, "recall@1": r,
                "hit@3": r, "hit@1": r, "mrr": r}
            for n, r in enumerate(recalls, 1)}


def test_decision_rejects_gains_that_come_with_regressions():
    base = rows([0, 0, 0, 1, 1])
    result = exp.decide({5: base, 10: rows([1, 1, 1, 0, 0])}, 0.05, 1)

    assert result["selected_depth"] == 5
    assert "too many questions got worse" in \
        result["comparisons"][10]["failed_rules"]
    assert exp.decide({5: base, 10: base}, 0.05, 1)["selected_depth"] == 5
