# Generation evaluation (current pipeline, 40 questions)

Same frozen dataset and settings as the retrieval baseline. Answers came from
`gemini-3.5-flash-lite`; no backup model was used. Raw output: `results.md`,
`results.json`, `latency.json` in this folder.

| Metric | Result |
|---|---|
| Answer success (answerable) | 84.4% (27/32) |
| Answers with a citation | 90.6% (29/32; the three misses are refusals) |
| No-answer accuracy (unanswerable) | 100% (8/8) |
| Estimated cost, 40 questions | about $0.084 (placeholder prices; reranking is most of it) |

| Latency, seconds | p50 | p95 |
|---|---|---|
| Retrieval total (embed, search, rerank), n = 40 | 2.54 | 3.03 |
| Generation, n = 37 | 1.33 | 5.61 |
| End to end, n = 37 | 4.10 | 8.10 |

Three questions needed no model call because every chunk fell below the 0.1
cutoff. Latency was measured once from one machine.

## Refusals
Only 2 of 8 unanswerable questions had no chunk above the cutoff, yet the model
refused all 8 (6 despite being given chunks). End-to-end refusal therefore works
on this set, with the model as the safeguard. Eight questions is a small sample.

## The five failed questions

| Q | Retrieval | What the system did | Cause |
|---|---|---|---|
| 17 | Evidence not retrieved | Refused (no chunk above cutoff) | Retrieval. The refusal was reasonable. |
| 18 | Evidence not retrieved | Answered "Yes" from an unrelated custom-CNN passage, with a citation | Retrieval, then generation: it should have refused. |
| 19 | Evidence retrieved first | Correct, cited answer: the classification report | **Scoring.** The keyword "glioma" is not needed to answer the question. |
| 28 | Half retrieved | Refused entirely, although the fallback half was in the sources | Retrieval, plus an all-or-nothing refusal rule in the prompt. |
| 31 | Evidence not retrieved | Refused | Retrieval. The refusal was correct. |

Given complete evidence in the top 3 (28 questions), answer success was 27/28.
The only miss, Q19, is a keyword problem, which would make it 28/28. The frozen
benchmark was not changed, so the official figure stays 84.4%.

## Limits
Keyword checks cannot judge faithfulness: Q18's answer passed the citation check
yet rested on the wrong passage. Answers were not read by hand beyond the five
failures. One document, 40 questions, a tuning set.
