# Evaluation results

Document: `Brain_Tumor_MRI_Classification_Project_Report.pdf` | chunk size 1000, overlap 200 | top-5, keep top-3, min relevance 0.1 | a chunk is relevant if it holds at least 100% of an evidence passage

Questions: 20 | errors: 0 | evaluation success rate: 100% | answerable scored: 16 of 16

| Metric | Vector order | Reranked | Production (cutoff + top-3) |
|---|---|---|---|
| hit@1 | 44% | 62% | 62% |
| hit@3 | 62% | 75% | 75% |
| hit@5 | 75% | 75% | n/a |
| recall@1 | 30% | 53% | 53% |
| recall@3 | 55% | 67% | 67% |
| recall@5 | 67% | 67% | n/a |
| mrr | 0.55 | 0.68 | 0.68 |

False refusals: 0% | correct refusals (retrieval level): 25%

Answers with a citation: 94% | answer success: 81% | no-answer accuracy: 100%

## Retrieval by category

| Category | View | Scored | Hit@1 | Hit@3 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|---|---|---|
| unseen | vector | 16 | 44% | 62% | 55% | 67% | 0.55 |
| unseen | reranked | 16 | 62% | 75% | 67% | 67% | 0.68 |
| unseen | production | 16 | 62% | 75% | 67% | n/a | 0.68 |

## Success and refusals by category

| Category | Questions | Evaluated without error | False refusals | Correct refusals |
|---|---|---|---|---|
| unseen | 16 | 16/16 (100%) | 0/16 | - |
| unseen_unanswerable | 4 | 4/4 (100%) | - | 1/4 |
| **all** | 20 | 20/20 (100%) | 0/16 | 1/4 |

## Questions

| # | Question | Status |
|---|---|---|
| 1 | Which four classes can the system assign to a brain MRI image? | PASS |
| 2 | How many images were used for training, validation and testing? | PASS |
| 3 | How well did the fine-tuned MobileNetV2 do on images it had never seen during training or model selection? | PASS |
| 4 | If the raw data has no validation folder, how is it split, and how is the split kept repeatable? | PASS |
| 5 | What kinds of random changes are applied to the training images as augmentation? | FAIL |
| 6 | What design trick lets MobileNetV2 get by with far less computation than an ordinary convolution? | PASS |
| 7 | What is the reason for leaving the Batch Normalization layers untouched while fine-tuning? | PASS |
| 8 | MRI scans are often greyscale, so how can they be fed into a network that was pretrained on colour pictures? | PASS |
| 9 | Is there any sign that the fine-tuned MobileNetV2 was overfitting at its best epoch? | FAIL |
| 10 | If a scan is classified as having no tumor, should the user take that as an all-clear? | PASS |
| 11 | What mistake did testing the offline assistant uncover, and how was it fixed? | PASS |
| 12 | Which of the two models is quicker at making predictions on a CPU, and by roughly how much? | PASS |
| 13 | Which tumor class gave MobileNetV2 the most trouble, and what do the authors suggest doing about it? | PASS |
| 14 | Did extending the fine-tuning schedule pay off? Describe how the two runs differed and what happened to test accuracy. | PASS |
| 15 | When the online AI mode is on, which language models can answer, and what information is kept from them? | PASS |
| 16 | How do the custom CNN and the MobileNetV2 base compare in size, and how long did each model take to train? | FAIL |
| 17 | How many different patients are represented in the brain MRI dataset? | PASS |
| 18 | How much disk space does each of the saved model files take up? | PASS |
| 19 | How many people took part in user testing of the web application? | PASS |
| 20 | How many seconds does the online AI assistant typically take to reply to a question? | PASS |
