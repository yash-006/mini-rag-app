# Frozen evaluation dataset

40 questions: 12 direct, 12 paraphrased, 8 multi-passage, 8 unanswerable.

Keep these the same for the baseline and every experiment compared with it:
`questions.json`, the PDF, and the matching rule (a chunk must contain 100% of
an evidence passage). If any of them must change, run the baseline again.

## Limitations

- **Evidence split across chunks counts as a miss.** A passage is matched against
  one chunk at a time. If two neighbouring chunks each hold part of it, neither
  counts, even when both are retrieved and the LLM could answer from them. Hit@K,
  Recall@K and MRR can therefore understate retrieval, and a change in chunking
  can move the scores only because passage boundaries fall differently.
  `unreachable_evidence` in `results.json` counts items that no chunk in the
  document holds in full.
- **Keyword checks are a heuristic** (only with `--generate`). They can accept a
  wrong answer that uses the right words (especially yes/no questions) and reject
  a correct answer worded in an unlisted way. Read failed answers by hand.
- Labels may not list every place that answers a question.
- One document and 40 questions: one answerable question is about 3 points.

## Now used for tuning

From the candidate depth experiment onwards, these 40 questions are used to
CHOOSE settings, so their scores are no longer an unbiased estimate. Before
claiming that a selected configuration is better, validate it once on new
questions that played no part in choosing it.
