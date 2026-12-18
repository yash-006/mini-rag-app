# Candidate depth experiment (depth-v1): negative result

**Question:** does retrieving 10 or 15 vector candidates, instead of 5, improve production Recall@3?

**Method:** ranked all 109 chunks for each question by cosine similarity, using the stored document vectors. Local top-5 matched Qdrant's top-5 for every question.

| Question | Evidence item | Best vector rank |
|---|---|---|
| Q17 | 1 | 7 |
| Q18 | 1 | 30 |
| Q28 | 1 | 8 |
| Q31 | 1 | 20 |
| Q31 | 2 | 22 |

| Candidate depth | Largest possible Recall@3 gain |
|---|---|
| 5 | 0 points |
| 10 | 4.69 points |
| 15 | 4.69 points |

**Rule fixed beforehand:** at least 5 points of gain.

**Decision:** keep top-k = 5. The rerank comparison was not run, and no rerank calls were spent.

**What this does not show**
- The gains are upper bounds. They assume the reranker would place Q17's and Q28's evidence in the top 3 with a score of at least 0.1, which was not tested.
- The result is for one document, 40 questions, and the current embedding model and chunking.
- 4.69 is close to the threshold. The threshold was not changed after seeing the result.
