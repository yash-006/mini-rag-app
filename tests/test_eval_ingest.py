"""Ingestion tests with a fake Gemini, fake Qdrant and fake clock. No quota used."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors

from scripts import eval_ingest, run_eval
from scripts.eval_ingest import (
    IngestError,
    RateLimiter,
    embed_with_retry,
    retry_delay,
    throttled_embeddings,
    verify_ingestion,
)
from src import vector_store


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(clock, per_minute=80):
    return RateLimiter(per_minute, clock=clock.time, sleep=clock.sleep)


def rate_error(delay="17s", quota="EmbedContentRequestsPerMinute", code=429):
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": quota}]}]

    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": delay})

    return errors.ClientError(code, {"error": {
        "code": code, "status": "RESOURCE_EXHAUSTED",
        "message": "Quota exceeded", "details": details,
    }})


class FakeGemini:
    """Allows 100 texts per minute, like the free tier."""

    def __init__(self, clock, fail_after=None):
        self.clock = clock
        self.fail_after = fail_after
        self.sent = []

    def __call__(self, texts):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise ConnectionError("network down")

        recent = sum(1 for t, _ in self.sent if self.clock.now - t < 60)

        if recent + len(texts) > 100:
            raise rate_error()

        self.sent += [(self.clock.now, text) for text in texts]

        return [[float(len(text)), 1.0] for text in texts]


class FakeQdrant:
    def __init__(self, fail_on_upsert=None):
        self.points = {}
        self.upserts = 0
        self.fail_on_upsert = fail_on_upsert

    def collection_exists(self, name):
        return True

    def create_payload_index(self, **kwargs):
        pass

    def delete(self, points_selector, **kwargs):
        wanted = points_selector.filter.must[0].match.value
        self.points = {
            key: p for key, p in self.points.items()
            if p.payload["document_id"] != wanted
        }

    def upsert(self, points, **kwargs):
        self.upserts += 1

        if self.upserts == self.fail_on_upsert:
            raise ConnectionError("upsert failed")

        self.points.update({p.id: p for p in points})

    def scroll(self, scroll_filter, **kwargs):
        wanted = scroll_filter.must[0].match.value

        return [
            p for p in self.points.values()
            if p.payload["document_id"] == wanted
        ], None


CHUNKS = [f"chunk number {i}" for i in range(109)]
DOCUMENT_ID = vector_store.make_document_id("doc.pdf")


def ingest(gemini, clock, cache, qdrant):
    with patch("src.vector_store.generate_embeddings", gemini), \
         patch("src.vector_store.get_qdrant_client", return_value=qdrant), \
         throttled_embeddings(cache, limiter(clock), 20, 5, 120):
        vector_store.store_chunks(CHUNKS, "doc.pdf")


def check(qdrant):
    verify_ingestion(qdrant, "mini_rag_eval", DOCUMENT_ID, CHUNKS)


def test_109_chunks_stay_under_the_limit(tmp_path):
    clock, qdrant = Clock(), FakeQdrant()
    gemini = FakeGemini(clock)

    ingest(gemini, clock, tmp_path / "cache.json", qdrant)

    for start, _ in gemini.sent:
        assert sum(1 for t, _ in gemini.sent if start <= t < start + 60) <= 80

    assert len(gemini.sent) == 109
    assert len(qdrant.points) == 109
    check(qdrant)


def test_retry_waits_for_the_delay_the_api_gave():
    clock = Clock()
    replies = [rate_error("17s"), [[1.0]]]

    def embed(batch):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert embed_with_retry(embed, ["a"], limiter(clock), 5, 120) == [[1.0]]
    assert clock.sleeps == [18.0]
    assert retry_delay(rate_error("17.5s")) == 17.5


@pytest.mark.parametrize("error,calls", [
    (rate_error("17s"), 3),                     # bounded: 1 try + 2 retries
    (rate_error("600s"), 1),                    # longer than the maximum wait
    (rate_error(quota="EmbedContentRequestsPerDay"), 1),
])
def test_retries_are_bounded(error, calls):
    attempts = []

    def embed(batch):
        attempts.append(1)
        raise error

    with pytest.raises(IngestError):
        embed_with_retry(embed, ["a"], limiter(Clock()), 2, 120)

    assert len(attempts) == calls


def test_other_errors_are_not_retried():
    attempts = []

    def embed(batch):
        attempts.append(1)
        raise rate_error(code=400)

    with pytest.raises(errors.ClientError):
        embed_with_retry(embed, ["a"], limiter(Clock()), 5, 120)

    assert len(attempts) == 1


def test_failed_embedding_writes_nothing_and_resumes(tmp_path):
    clock, qdrant, cache = Clock(), FakeQdrant(), tmp_path / "cache.json"

    with pytest.raises(ConnectionError):
        ingest(FakeGemini(clock, fail_after=60), clock, cache, qdrant)

    assert qdrant.points == {}
    assert len(json.loads(cache.read_text())) == 60

    retry = FakeGemini(clock)
    ingest(retry, clock, cache, qdrant)

    assert len(retry.sent) == 49                 # only the missing chunks
    check(qdrant)


def test_partial_upsert_is_rejected_then_repaired_without_duplicates(tmp_path):
    clock, cache = Clock(), tmp_path / "cache.json"
    qdrant = FakeQdrant(fail_on_upsert=2)

    with pytest.raises(ConnectionError):
        ingest(FakeGemini(clock), clock, cache, qdrant)

    assert len(qdrant.points) == 64

    with pytest.raises(IngestError, match="found 64"):
        check(qdrant)

    again = FakeGemini(clock)
    ingest(again, clock, cache, qdrant)

    assert again.sent == []                      # no quota spent twice
    assert len(qdrant.points) == 109
    check(qdrant)


def test_skip_ingest_with_incomplete_document_evaluates_nothing(tmp_path):
    document = tmp_path / "d.txt"
    document.write_text("Some stored text that is long enough.", encoding="utf-8")
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps(
        [{"question": "q", "expect_no_answer": True}]
    ), encoding="utf-8")

    with patch("scripts.run_eval.get_qdrant_client", return_value=FakeQdrant()), \
         patch("src.retriever.retrieve_chunks") as retrieve, \
         pytest.raises(SystemExit, match="nothing was evaluated"):
        run_eval.main(["--document", str(document), "--gold", str(gold),
                       "--output-dir", str(tmp_path), "--skip-ingest"])

    retrieve.assert_not_called()


def test_app_embedding_function_is_restored(tmp_path):
    original = vector_store.generate_embeddings

    with throttled_embeddings(tmp_path / "c.json", limiter(Clock()), 20, 5, 120):
        assert vector_store.generate_embeddings is not original

    assert vector_store.generate_embeddings is original
    assert eval_ingest.BATCH_SIZE == 50
