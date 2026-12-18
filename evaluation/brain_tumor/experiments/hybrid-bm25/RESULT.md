# Hybrid search (BM25 + vector): negative result

Offline diagnosis, 32 answerable questions, candidate stage (before reranking),
using saved embeddings and no API calls. Fusion: reciprocal rank fusion, k=60,
equal weights, fixed before the run. BM25 was a simple local implementation
(k1=1.5, b=0.75, stopwords removed, trailing "s" stripped).

| Metric | Vector | BM25 | Fusion |
|---|---|---|---|
| Recall@1 | 48.96% | 30.21% | 38.02% |
| Recall@3 | 75.00% | 44.27% | 60.94% |
| Recall@5 | 89.06% | 56.25% | 73.44% |
| Hit@1 | 59.38% | 37.50% | 46.88% |

Recall@5, fusion against vector:

- Improved: Q28 (0.5 to 1.0).
- Worse: Q13, Q15, Q19, Q20, Q21 (1.0 to 0.0), Q30 (1.0 to 0.5).

Other weights (BM25 0.25, 0.5 or 1.0; k 10 or 60), tried afterwards as an
exploratory check, did not beat vector search on Recall@5.

**Decision:** hybrid search is not adopted. The result applies to this document,
question set and BM25 implementation.
