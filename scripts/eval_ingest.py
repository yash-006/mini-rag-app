"""
Rate-limited, resumable ingestion for the evaluation only. The app is unaffected.

store_chunks() embeds every chunk before it deletes or writes anything, so only
its embedding call is wrapped here. Finished embeddings are saved to disk, so a
failed run continues where it stopped instead of spending quota again.
"""

import hashlib
import json
import os
import re
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

from qdrant_client import models

from src import vector_store
from src.embeddings import BATCH_SIZE, EMBEDDING_DIMENSION, MODEL_NAME

WINDOW_SECONDS = 60.0
# Extra wait on top of the delay the API asks for.
SAFETY_SECONDS = 1.0


class IngestError(RuntimeError):
    pass


class RateLimiter:
    """At most `per_minute` texts in any 60 second window."""

    def __init__(self, per_minute: int, clock=time.monotonic, sleep=time.sleep):
        self.per_minute = per_minute
        self.clock = clock
        self.sleep = sleep
        self.sent = deque()  # (time, number of texts)

    def wait(self, count: int) -> None:
        while True:
            now = self.clock()

            while self.sent and now - self.sent[0][0] >= WINDOW_SECONDS:
                self.sent.popleft()

            if sum(n for _, n in self.sent) + count <= self.per_minute:
                break

            self.sleep(WINDOW_SECONDS - (now - self.sent[0][0]))

        self.sent.append((now, count))


def retry_delay(error: Exception) -> float | None:
    """Seconds the API asked us to wait, if it said."""

    body = getattr(error, "details", None)

    if isinstance(body, dict):
        for detail in body.get("error", body).get("details", []):
            value = str(detail.get("retryDelay", ""))

            if value.endswith("s"):
                return float(value[:-1])

    match = re.search(r"retry in ([\d.]+)\s*s", str(error), re.IGNORECASE)

    return float(match.group(1)) if match else None


def embed_with_retry(
    embed, batch, limiter, max_retries: int, max_wait: float
) -> list:
    """Retry only 429 errors, a limited number of times."""

    for attempt in range(max_retries + 1):
        limiter.wait(len(batch))

        try:
            return embed(batch)
        except Exception as error:
            if getattr(error, "code", None) != 429:
                raise

            if "PerDay" in str(error):
                raise IngestError(
                    "Daily embedding quota is used up. Run again after it resets."
                ) from error

            delay = retry_delay(error)

            if delay is None:
                delay = min(5 * 2 ** attempt, max_wait)

            if attempt == max_retries or delay > max_wait:
                raise IngestError(
                    f"Still rate limited after {attempt} retries "
                    f"(API asked for {delay:.0f}s): {str(error)[:200]}"
                ) from error

            print(f"  Rate limited. Retry {attempt + 1}/{max_retries} "
                  f"in {delay + SAFETY_SECONDS:.0f}s ...")
            limiter.sleep(delay + SAFETY_SECONDS)


def cache_key(text: str) -> str:
    settings = [MODEL_NAME, EMBEDDING_DIMENSION, "RETRIEVAL_DOCUMENT", text]

    return hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()


def save_cache(path: Path, cache: dict) -> None:
    """Write to a temporary file first, so a stop cannot corrupt the cache."""

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(cache), encoding="utf-8")
    os.replace(temporary, path)


@contextmanager
def throttled_embeddings(
    cache_path: Path,
    limiter: RateLimiter,
    batch_size: int,
    max_retries: int,
    max_wait: float,
):
    """While active, store_chunks() embeds in small, paced, cached batches."""

    original = vector_store.generate_embeddings
    batch_size = min(batch_size, limiter.per_minute, BATCH_SIZE)

    def paced(text_chunks: list[str]) -> list:
        cache = {}

        if cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))

        missing = [
            text for text in dict.fromkeys(text_chunks)
            if cache_key(text) not in cache
        ]
        reused = len(text_chunks) - len(missing)

        if reused:
            print(f"  Reusing {reused} saved embeddings.")

        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            vectors = embed_with_retry(
                original, batch, limiter, max_retries, max_wait
            )
            cache.update(zip(map(cache_key, batch), vectors))
            save_cache(cache_path, cache)
            print(f"  Embedded {start + len(batch)}/{len(missing)}")

        return [cache[cache_key(text)] for text in text_chunks]

    vector_store.generate_embeddings = paced

    try:
        yield
    finally:
        vector_store.generate_embeddings = original


def verify_ingestion(client, collection: str, document_id: str, chunks) -> None:
    """Refuse to evaluate unless exactly these chunks are stored, once each."""

    stored, offset = [], None
    only_this_document = models.Filter(must=[
        models.FieldCondition(
            key="document_id", match=models.MatchValue(value=document_id)
        )
    ])

    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=only_this_document,
            limit=100,
            offset=offset,
            with_payload=["chunk_index", "text"],
            with_vectors=False,
        )
        stored += [(p.payload["chunk_index"], p.payload["text"]) for p in points]

        if offset is None:
            break

    if sorted(stored) != list(enumerate(chunks)):
        raise IngestError(
            f"Incomplete or outdated document in '{collection}': found "
            f"{len(stored)} points, expected {len(chunks)} matching chunks. "
            "Run again without --skip-ingest."
        )
