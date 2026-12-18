"""Rewrite experiment tests. All APIs are mocked: no quota used."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors

from scripts import run_rewrite_experiment as rw
from scripts.eval_ingest import RateLimiter
from src import retriever

PARAGRAPHS = [f"Topic {i:02d} fact: " + f"detail{i:02d} " * 95 for i in range(12)]


def passage(p):
    return f"Topic {p:02d} fact: detail{p:02d} detail{p:02d}"


def one_hot(i, size=13):
    return [1.0 if j == i else 0.01 for j in range(size)]


def test_more_rewrites_do_not_outweigh_the_original():
    original = [0, 1, 2, 3]
    other = [3, 2, 1, 0]

    assert rw.fuse(original, [other]) == rw.fuse(original, [other] * 3)
    assert rw.fuse(original, [other] * 3)[0] == 0   # tie goes to the original
    assert rw.fuse(original, []) == original


def test_queries_are_deduplicated_and_capped():
    raw = json.dumps(["What is X?", "a", "A ", "b", "c", "d"])

    assert rw.clean_queries(raw, "what is x?") == ["a", "b", "c"]

    with pytest.raises(ValueError):
        rw.clean_queries('{"q": 1}', "x")


def test_busy_model_is_retried_but_other_errors_are_not():
    busy = errors.ServerError(503, {"error": {"code": 503, "message": "busy"}})
    call = MagicMock(side_effect=[busy, "ok"])

    assert rw.call_with_retry(call, "q", RateLimiter(100), sleep=lambda s: None) == "ok"

    bad = MagicMock(side_effect=ValueError("bad"))

    with pytest.raises(ValueError):
        rw.call_with_retry(bad, "q", RateLimiter(100), sleep=lambda s: None)

    assert bad.call_count == 1


def test_unavailable_model_is_reported():
    client = MagicMock()
    client.models.get.side_effect = errors.ClientError(
        404, {"error": {"code": 404, "message": "not found"}})

    with patch("scripts.run_rewrite_experiment.get_gemini_client",
               return_value=client):
        assert rw.main(["check"]) == 1


class World:
    """Original queries rank chunks 0..11; a rewrite points at one chunk."""

    def __init__(self, chunks, targets):
        self.chunks = chunks
        self.targets = targets          # question -> chunk its rewrite finds
        self.llm_calls = 0
        self.embed_calls = 0
        self.rerank_calls = []

    def generate(self, model, contents, config):
        self.llm_calls += 1
        question = contents.split("Question: ")[1]
        queries = [f"find {self.targets[question]}"] if question in self.targets else []

        return SimpleNamespace(
            text=json.dumps(queries), model_version="fake",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100, candidates_token_count=20,
                thoughts_token_count=5),
        )

    def embed(self, text, *args):
        self.embed_calls += 1

        if text.startswith("find "):
            return one_hot(int(text.split()[1]))

        return [1.0 - i / 20 for i in range(13)]

    def scroll(self, **kwargs):
        return [
            SimpleNamespace(payload={"chunk_index": i}, vector=one_hot(i))
            for i in range(len(self.chunks))
        ], None

    def rerank(self, question, candidates, delay):
        self.rerank_calls.append(question)
        return scored(candidates, question, self.wanted)


def scored(candidates, question, wanted):
    out = [{**c, "rerank_score": 0.9 if c["chunk_index"] == wanted.get(question)
            else 0.05} for c in candidates]

    return sorted(out, key=lambda c: -c["rerank_score"])


def build(tmp_path, answerable_targets):
    """answerable_targets: paragraph number holding each question's evidence."""

    document = tmp_path / "d.txt"
    document.write_text("\n".join(PARAGRAPHS), encoding="utf-8")
    text = rw.run_eval.load_document_text(document)
    chunks = rw.exp.chunk_text(text, 1000, 200)
    spans = rw.exp.chunk_spans(text, chunks)

    def chunk_of(p):
        found = rw.exp.evidence_spans(text, [passage(p)])
        return next(i for i, s in enumerate(spans)
                    if rw.covered_evidence(s, found))

    gold = [{"question": f"q{p}", "evidence": [passage(p)]}
            for p in answerable_targets]
    gold.append({"question": "none", "expect_no_answer": True})
    (tmp_path / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    wanted = {f"q{p}": chunk_of(p) for p in answerable_targets}
    world = World(chunks, dict(wanted))
    world.wanted = wanted

    baseline = {"questions": {}}

    for item in gold:
        retrieved = [
            {"chunk_index": i, "text": chunks[i], "score": 0.5} for i in range(5)
        ]
        baseline["questions"][item["question"]] = {
            "retrieved": retrieved,
            "reranked": scored(retrieved, item["question"], wanted),
        }

    (tmp_path / "base.json").write_text(json.dumps(baseline), encoding="utf-8")

    def run(step):
        client = MagicMock()
        client.models.generate_content.side_effect = world.generate

        with patch("scripts.run_rewrite_experiment.get_gemini_client",
                   return_value=client), \
             patch("src.retriever.generate_embedding", world.embed), \
             patch("scripts.run_rewrite_experiment.get_qdrant_client",
                   return_value=world), \
             patch("scripts.run_rewrite_experiment.verify_ingestion"), \
             patch("scripts.run_depth_experiment.rerank_all", world.rerank):
            return rw.main([
                step, "--document", str(document),
                "--gold", str(tmp_path / "gold.json"), "--name", "t",
                "--experiments-dir", str(tmp_path / "exp"),
                "--baseline-cache", str(tmp_path / "base.json"),
                "--llm-rpm", "100", "--delay", "0",
            ])

    def read(name):
        return json.loads((tmp_path / "exp" / "t" / name).read_text("utf-8"))

    return SimpleNamespace(world=world, run=run, read=read)


def test_both_gates_pass_when_rewrites_recover_evidence(tmp_path):
    setup = build(tmp_path, [0, 8, 9])
    setup.run("rank")
    setup.run("compare")

    assert setup.read("gate1.json")["passed"]
    assert setup.read("gate2.json")["passed"]
    cost = setup.read("cost.json")
    assert cost["llm_calls"] == 4
    assert cost["output_tokens"] == 100          # includes thinking tokens
    assert cost["estimated_llm_cost_usd"] > 0
    assert "rewrite_latency_s" in cost


def test_reruns_use_the_cache_and_app_settings_are_unchanged(tmp_path):
    setup = build(tmp_path, [0, 8, 9])
    original = retriever.generate_embedding
    setup.run("rank")
    setup.run("compare")
    world = setup.world
    calls = (world.llm_calls, world.embed_calls, len(world.rerank_calls))
    setup.run("rank")
    setup.run("compare")

    assert (world.llm_calls, world.embed_calls, len(world.rerank_calls)) == calls
    assert retriever.generate_embedding is original
    assert retriever.COLLECTION_NAME == "mini_rag_documents"


def test_failed_gate_one_stops_before_any_rerank(tmp_path):
    setup = build(tmp_path, [0, 1, 2])           # nothing left to gain
    setup.run("rank")

    assert not setup.read("gate1.json")["passed"]

    with pytest.raises(SystemExit, match="stop further"):
        setup.run("compare")

    assert setup.world.rerank_calls == []


def test_a_failed_rewrite_gives_no_decision(tmp_path):
    setup = build(tmp_path, [0, 8, 9])
    del setup.world.targets["q8"]
    real = setup.world.generate

    def broken(model, contents, config):
        if contents.endswith("q8"):
            raise ValueError("bad output")
        return real(model, contents, config)

    setup.world.generate = broken

    assert setup.run("rank") == 1
    with pytest.raises(SystemExit, match="rank"):
        setup.run("compare")
