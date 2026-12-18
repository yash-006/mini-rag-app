# Unseen validation (20 questions)

16 answerable and 4 unanswerable questions, AI-generated, labelled and validated
offline, committed, then run once with the unchanged production pipeline
(`--generate`, model `gemini-3.5-flash-lite`, zero execution errors). All scores
below are the frozen scores; nothing was recomputed or tuned. Raw output is in
`run1/`. Questions and keywords are in `questions.json`.

## Results against the tuning set

| Metric | Tuning set (32 answerable) | Unseen set (16 answerable) |
|---|---|---|
| Production Hit@1 | 84.4% | 62.5% |
| Production Hit@3 | about 91% | 75.0% |
| Production Recall@3 | 89.06% | 67.19% |
| MRR | 0.87 | 0.68 |
| Vector-order Recall@3 / Recall@5 | 75.0% / 89.06% | 54.69% / 67.19% |
| Answer success | 84.4% (27/32) | 81.25% (13/16) |
| Citation present | 90.6% (29/32) | 93.75% (15/16) |
| No-answer accuracy | 100% (8/8) | 100% (4/4) |
| Retrieval-level correct refusals | 2/8 | 1/4 |
| Retrieval median / p95 (s) | 2.54 / 3.03 | 2.48 / 3.09 |
| End-to-end median / p95 (s) | 4.10 / 8.10 | 3.36 / 4.47 |

Intervals are wide: 13/16 is roughly 57% to 93% (95% Wilson). Latency is one run
on one machine with free-tier APIs. As before, vector Recall@5 equals reranked
Recall@3 (67.19%): every miss happened when candidates were chosen, and the
reranker discarded nothing it was given. Four questions (Q1, Q2, Q9, Q13) had no
labelled evidence in the top 5 at all.

## The three failed answers

| Q | Retrieval Recall@3 | What happened | Classification |
|---|---|---|---|
| 5 | 1.0 | Correct, cited answer listing flip, rotation and zoom | **Confirmed scoring error.** The keyword `rotat` has no `*`, and matching is whole-word, so "rotation" is rejected. Not a retrieval or generation failure. |
| 9 | 0.0 | Refused although three chunks were supplied | **Confirmed retrieval failure.** The needed fact appears once in the report, and the model, given no chunk containing it, refused correctly. Its rank was not recorded. |
| 16 | 0.25 | Cited figures for both models, but gave 2.4 million parameters for MobileNetV2 | **Mixed.** The keyword requires "2.26 million" (the base network the question names). The answer used the whole-model figure from Table 4.5, so it is not simply a scorer error. Only 1 of 4 labelled passages was retrieved. |

Scoring Q5 correctly would give 14/16 (87.5%). This is not adopted; the frozen
81.25% stands. The answer text above Q5 and Q16 was condensed when reported, so
the exact answers are in `run1/results.json`.

## Passed despite low retrieval Recall@3

| Q | Recall@3 | Why the answer was still correct |
|---|---|---|
| 1 | 0.0 | The four classes also appear in the introduction and objectives; only the abstract was labelled. |
| 2 | 0.0 | The answer includes the total, 2,443, which appears only in Table 3.1; only the abstract was labelled. |
| 13 | 0.0 | The wording of the answer matches the discussion section, which covers both parts in one passage; the labels expected two other sections. |
| 15 | 0.5 | The privacy half is also stated in the same assistant paragraph as the model names. |

**Confirmed:** each of these facts occurs in a passage the labels do not list
(the incomplete alternative evidence problem). **Not confirmed:** that the
retrieved chunks were those passages, because chunk numbers were not captured in
the reported output. Treat the retrieval scores for these four as conservative.
If all four had been fully credited, Recall@3 would be about 89%, but that is an
unverified estimate, not a result.

## Scoring limitations observed
- **Keywords.** Matching is whole-word unless a term ends in `*`; one unseen
  keyword (Q5) missed this. Required figures can reject an equivalent correct
  one (Q16). Keywords cannot judge correctness of reasoning.
- **Citations.** "Citation present" (15/16, the miss being the refusal) only checks
  that a `[n]` appears. Citation correctness, whether the cited chunk supports the
  claim, was not measured.
- **Evidence labels.** Facts repeated in the report need every copy listed. The
  100% rule counts evidence split across chunks as a miss, and Q16's four labelled
  items make full recall hard.

## Unanswerable questions
All four were refused. Only one (Q19, no chunk above the cutoff) was refused at
retrieval level without calling the model; the model refused the other three.

## What this does and does not show
The system answered 13 of 16 new questions on the same document, with retrieval
metrics lower than on the tuning set. It does not show performance on other
documents, with human-written questions, or at a precision better than a few
questions' worth. No settings were changed as a result.
