import re


def contains_any(text: str, phrases: list[str]) -> bool:
    """True if the text contains at least one phrase (ignores upper/lower case)."""

    lowered = text.lower()

    return any(phrase.lower() in lowered for phrase in phrases)


def first_relevant_rank(chunks: list[dict], phrases: list[str]) -> int | None:
    """Position (starting at 1) of the first chunk with evidence, or None."""

    for position, chunk in enumerate(chunks, start=1):
        if contains_any(chunk.get("text", ""), phrases):
            return position

    return None


def keywords_present(answer: str, keywords: list) -> bool:
    """
    Lightweight check that an answer covers every part of a question.

    Each item in `keywords` must match. An item is one term, or a list of
    accepted alternatives. Terms match whole words only ("eight" is not found
    in "weight"); end a term with * to match a word start ("overfit*").
    """

    text = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", answer)   # drop citations
    text = text.casefold().replace("\u2212", "-").replace("\u2019", "'")
    text = text.replace("*", "").replace("`", "")            # markdown marks

    def found(term: str) -> bool:
        prefix = term.endswith("*")
        term = term.rstrip("*").casefold()
        # Not glued to a word, and "15" must not match inside "0.15".
        pattern = r"(?<!\w)(?<!\d\.)" + re.escape(term)

        if not prefix:
            pattern += r"(?!\w)(?!\.\d)"

        return re.search(pattern, text) is not None

    return all(
        any(found(term) for term in ([item] if isinstance(item, str) else item))
        for item in keywords
    )


def is_no_answer(answer: str) -> bool:
    """True if the answer is the polite 'could not find' reply."""

    return "could not find relevant information" in answer.lower()

# ---------------- EVIDENCE MATCHING ----------------

# A chunk is relevant only if it holds the WHOLE passage. Passages are short and
# self-contained, so a chunk missing part of one can be missing the answer.
MIN_EVIDENCE_COVERAGE = 1.0

# Very short passages ("index register") match too many unrelated chunks.
MIN_EVIDENCE_CHARS = 20


def normalise(text: str) -> str:
    """Ignore differences in spacing, line breaks and upper/lower case."""

    return " ".join(text.split()).casefold()


def chunk_spans(document_text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """(start, end) of every chunk inside the normalised document."""

    document = normalise(document_text)
    spans = []
    previous_start = -1

    for chunk in chunks:
        piece = normalise(chunk)
        start = document.find(piece, previous_start + 1)

        if start < 0:
            raise ValueError("A chunk could not be located in the document.")

        spans.append((start, start + len(piece)))
        previous_start = start

    return spans


def evidence_spans(
    document_text: str,
    evidence: list,
) -> list[list[tuple[int, int]]]:
    """
    For each required evidence item, every place it appears.

    An item is one passage, or a list of alternative passages that state the
    same fact (abstract, table, body). Finding ANY alternative satisfies it.
    """

    document = normalise(document_text)
    all_spans = []

    for item in evidence:
        alternatives = [item] if isinstance(item, str) else item
        spans = []

        for passage in alternatives:
            piece = normalise(passage)

            if len(piece) < MIN_EVIDENCE_CHARS:
                raise ValueError(
                    f"Evidence passage is shorter than {MIN_EVIDENCE_CHARS} "
                    f"characters: {passage!r}"
                )

            start = document.find(piece)

            if start < 0:
                raise ValueError(f"Evidence not found in document: {passage[:80]!r}")

            while start >= 0:
                spans.append((start, start + len(piece)))
                start = document.find(piece, start + 1)

        all_spans.append(spans)

    return all_spans


def covered_evidence(
    chunk_span: tuple[int, int],
    evidence: list[list[tuple[int, int]]],
    min_coverage: float = MIN_EVIDENCE_COVERAGE,
) -> set[int]:
    """Indexes of the passages that this chunk covers well enough."""

    chunk_start, chunk_end = chunk_span
    covered = set()

    for index, occurrences in enumerate(evidence):
        for start, end in occurrences:
            overlap = min(chunk_end, end) - max(chunk_start, start)

            # Share of the PASSAGE inside the chunk, not of the chunk.
            if overlap / (end - start) >= min_coverage:
                covered.add(index)
                break

    return covered


# ---------------- RANKING METRICS ----------------
# `relevance` has one set per ranked chunk: the passages that chunk covers.

def hit_at_k(relevance: list[set[int]], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def recall_at_k(relevance: list[set[int]], k: int, evidence_count: int) -> float:
    if evidence_count < 1:
        raise ValueError("Recall needs at least one evidence passage.")

    found = set().union(*relevance[:k])

    return len(found) / evidence_count


def reciprocal_rank(relevance: list[set[int]]) -> float:
    for position, covered in enumerate(relevance, start=1):
        if covered:
            return 1 / position

    return 0.0


def ranking_metrics(
    relevance: list[set[int]],
    evidence_count: int,
    ks: tuple[int, ...],
) -> dict:
    metrics = {}

    for k in ks:
        metrics[f"hit@{k}"] = hit_at_k(relevance, k)
        metrics[f"recall@{k}"] = recall_at_k(relevance, k, evidence_count)

    metrics["mrr"] = reciprocal_rank(relevance)

    return metrics


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], percent: float) -> float | None:
    """Percentile with linear interpolation between neighbouring values."""

    if not values:
        return None

    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
