# Query rewriting (rewrite-v1): negative result

**Question:** does rewriting each question into one to three search queries, then
fusing their vector rankings with the original, put more of the needed evidence
into the top 5 candidates?

**Setup (fixed before the run):** `gemini-3.5-flash-lite`; the prompt stored in
`scripts/run_rewrite_experiment.py`; weighted reciprocal rank fusion (k = 60) in
which the original query weighs as much as all its rewrites together; 32
answerable questions; no changes to the dataset, scoring rules or pipeline.

**Gate 1 (candidate Recall@5, needs +5 points and at most 1 question worse):**

| | Original | With rewriting |
|---|---|---|
| Candidate Recall@5 | 89.06% | 85.94% |

That is 3.12 points lower, equal to one fully lost question. No question improved
and two got worse. Per-question changes, the rewrites themselves and the extra
latency and cost are in `gate1.json`, `rewrites.json` and `cost.json`.

**Decision:** gate 1 failed. Gate 2 (reranking) was not run and no rerank calls
were spent. The existing retrieval configuration is kept, and no further
retrieval optimisation is planned for this project.

**Limits:** one document, one rewriting prompt and one model on 32 questions. A
different prompt or model might behave differently; this result does not say
rewriting can never help.
