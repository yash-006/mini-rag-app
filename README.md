# Mini RAG

A small retrieval-augmented generation (RAG) app with a documented evaluation. Paste text or upload a PDF/TXT file, ask a question, and get an answer with numbered citations (`[1]`, `[2]`) that point to the source snippets shown below it. The repository also contains a reproducible evaluation harness and the results of three experiments that were rejected.

- **Live app:** https://ragiify.streamlit.app
- **Author:** Yash Srivastava

## Architecture

```mermaid
flowchart LR
    A[Paste text / upload PDF or TXT] --> B[Extract text]
    B --> C[Chunk: 1000 chars, 200 overlap]
    C --> D[Gemini embeddings, 3072 dims]
    D --> E[(Qdrant Cloud)]
    Q[Question] --> F[Gemini query embedding]
    F --> G[Qdrant top-5, filtered by document]
    E --> G
    G --> H[Cohere rerank, keep top-3 above 0.1]
    H --> I[Gemini answer with citations]
    I --> J[Answer + sources + timing and cost]
```

| Part | Choice |
|---|---|
| Embeddings | Google `gemini-embedding-001`, 3072 dimensions (document and query task types) |
| Vector store | Qdrant Cloud, cosine, payload indexes on `document_id` and `chunk_index` |
| Reranker | Cohere `rerank-v5.0-fast`, minimum relevance 0.1 |
| LLM | `gemini-3.5-flash-lite`, with `gemini-3.6-flash` as backup on temporary errors |
| Prompt rules | Use only the numbered sources, cite as `[n]`, reply with a fixed sentence if the answer is missing |
| UI | Streamlit |

If no chunk passes the 0.1 relevance cutoff, the app replies "no answer" without calling the LLM. Re-uploading a document with the same name replaces it (stable point IDs, embed before delete).

## Evaluation methodology

The evaluation lives in `scripts/` and `evaluation/` and never touches the app's Qdrant collection (it uses `mini_rag_eval`).

- **Documents and questions.** A 37-page project report (109 chunks). A frozen **tuning set** of 40 questions (12 direct, 12 paraphrased, 8 multi-passage, 8 unanswerable) and an **unseen set** of 20 questions (16 answerable, 4 unanswerable) written after the pipeline settings were fixed.
- **Relevance labels.** Each answerable question lists the passages needed to answer it; a fact that appears in several places lists each copy as an alternative. A retrieved chunk counts only if it contains **100% of a passage**, so a chunk cut off before the answer scores nothing.
- **Retrieval metrics.** Hit@K, Recall@K (share of required passages found) and MRR, reported for vector order, reranked order and the production view (cutoff plus top-3), per question category.
- **Refusals.** Retrieval level (no chunk above the cutoff) and answer level (the model's fixed refusal sentence).
- **Generation metrics.** An answer passes if it has a citation, is not a refusal and contains every required keyword group (alternatives allowed, whole-word matching).
- **Latency.** Per-stage timings (embedding, search, rerank, generation) from live calls only. Cached runs never produce latency numbers.
- **Hygiene.** Labels were validated offline against the extracted text, datasets were committed before runs, and the tuning set was never edited after its baseline.

## Results

Production settings (top-5 retrieval, top-3 kept, cutoff 0.1) did not change at any point.

| | Tuning set (40 q) | Unseen set (20 q) |
|---|---|---|
| Production Hit@1 | 84.38% | 62.50% |
| Production Recall@3 | 89.06% | 67.19% |
| Answer success | 84.4% (27/32) | 81.25% (13/16) |
| No-answer accuracy | 100% (8/8) | 100% (4/4) |
| Execution errors | 0 | 0 |

Reranking was worth keeping: on the tuning set it raised Hit@1 from 59.4% to 84.4% and Recall@3 from 75.0% to 89.1%.

With so few questions the answer-success difference (84.4% vs 81.25%) is well inside the noise: 95% Wilson intervals are roughly 68-93% (27/32) and 57-93% (13/16). Retrieval metrics fell more (Hit@1 84.4% to 62.5%, Recall@3 89.06% to 67.19%). The per-question analysis shows that the misses are again candidate-stage (the reranker discarded nothing it was given), and that four questions with low retrieval scores were answered correctly from passages the labels did not list, so the frozen retrieval scores are conservative by an amount that was not quantified. Of the three failed answers, one (Q5) was a confirmed keyword-scoring error, one (Q9) a confirmed retrieval failure and one (Q16) a mix. The frozen scores were left unchanged.

Latency on the tuning set (one machine, free-tier APIs): retrieval median 2.5 s (p95 3.0 s); end to end median 4.1 s (p95 8.1 s). Estimated cost is about $0.002 per question, mostly reranking, using placeholder prices in `src/metrics.py`.

Unseen latency: retrieval median 2.5 s, end to end median 3.4 s (p95 4.5 s, 19 model calls).

Details: [`evaluation/brain_tumor/generate/ANALYSIS.md`](evaluation/brain_tumor/generate/ANALYSIS.md) (tuning set) and [`evaluation/brain_tumor/unseen/ANALYSIS.md`](evaluation/brain_tumor/unseen/ANALYSIS.md) (unseen set).

## Experiments that were not adopted

Each was run against the frozen tuning set with its acceptance rule fixed in advance. None was adopted.

| Experiment | Result | Why not adopted |
|---|---|---|
| **Deeper retrieval** (top-10/15 instead of 5) | The missing evidence ranked 7, 8, 20, 22 and 30 of 109. The best possible Recall@3 gain was 4.69 points. | Below the 5-point bar, so no rerank calls were spent. Most misses were too far down for any realistic depth. |
| **Hybrid search** (BM25 + vector, rank fusion) | Candidate Recall@5 fell from 89.06% to 73.44%; one question improved and six got worse. | The failures were wording mismatches, where keywords add noise instead of help. |
| **Query rewriting** (LLM rewrites, weighted rank fusion) | Candidate Recall@5 fell from 89.06% to 85.94%, with no gains. | Failed the first gate, and every query would cost an extra LLM call. |

Write-ups are in `evaluation/brain_tumor/experiments/`.

## Limitations

- **Small datasets.** 32 and 16 answerable questions: one question is worth 3 to 6 points, so small differences are not meaningful.
- **AI-generated questions.** The validation questions were AI-generated, and the tuning questions were drafted with an AI assistant and reviewed by the author. They may share stylistic patterns and do not represent real user queries.
- **Same-document evaluation.** Everything was measured on one document. The unseen set tests new questions, not new documents or domains.
- **Keyword-based scoring.** Keyword checks can pass a wrong answer that uses the right words and fail a correct one worded differently, and they cannot judge faithfulness. One tuning failure and one unseen failure (Q5) were keyword faults. A citation check only confirms that a `[n]` is present, not that the cited chunk supports the claim.
- **Split and incomplete evidence labels.** The 100% rule counts evidence cut across two chunks as a miss, even when both chunks are retrieved. Facts repeated in the report must have every copy listed, and four unseen questions were answered correctly from unlisted passages. Retrieval scores can therefore understate quality.
- **Tuning-set reuse.** The tuning set was reused to reject three changes, so its scores are not an unbiased estimate; use the unseen figures for generalisation.
- **Refusals.** At retrieval level only 2 of 8 unanswerable tuning questions had no chunk above the cutoff; the LLM refused the rest (8/8 in total). The model is the main safeguard.
- **Prompt design.** The prompt allows only a full answer or a full refusal, so a partly supported question can be refused entirely.
- **Operations.** Shared demo database, free-tier rate limits, cost figures from placeholder prices, no OCR (scanned PDFs fail), citations point to chunks not pages, latency from one machine.

## Run it

```powershell
git clone https://github.com/yash-006/mini-rag-app.git
cd mini-rag-app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env        # then fill in the four keys
python -m scripts.reset_collection   # WARNING: deletes the app's collection
streamlit run app.py
python -m pytest -q
```

Reproduce the evaluation (put your own PDF in `evaluation\local\`, which is git-ignored):

```powershell
$doc = "evaluation\local\<your-document>.pdf"
$gold = "evaluation\brain_tumor\questions.json"
python -m scripts.run_eval --check-labels --document $doc --gold $gold --output-dir evaluation\brain_tumor
python -m scripts.run_eval --document $doc --gold $gold --output-dir evaluation\brain_tumor --delay 8
python -m scripts.run_eval --document $doc --gold $gold --output-dir evaluation\brain_tumor\generate --generate --skip-ingest --delay 8
```

The report used in this evaluation is private and not included, so those commands need a comparable document and your own labelled questions.

## Project structure

```
app.py                  Streamlit interface
src/                    chunking, embeddings, Qdrant store, retriever, reranker, generator
scripts/                run_eval (metrics, latency), eval_ingest (rate-limited ingestion),
                        run_depth_experiment, run_rewrite_experiment
tests/                  unit tests with mocked APIs (no keys needed)
evaluation/             datasets, results and experiment write-ups (sample_document.txt and
                        the files beside it are a small smoke test)
```

## Credits

Built with [Streamlit](https://streamlit.io), [Qdrant](https://qdrant.tech), Google Gemini and [Cohere](https://cohere.com).
