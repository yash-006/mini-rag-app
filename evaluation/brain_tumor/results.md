# Evaluation results

Document: `Brain_Tumor_MRI_Classification_Project_Report.pdf` | chunk size 1000, overlap 200 | top-5, keep top-3, min relevance 0.1 | a chunk is relevant if it holds at least 100% of an evidence passage

Questions: 40 | errors: 0 | evaluation success rate: 100% | answerable scored: 32 of 32

| Metric | Vector order | Reranked | Production (cutoff + top-3) |
|---|---|---|---|
| hit@1 | 59% | 84% | 84% |
| hit@3 | 81% | 91% | 91% |
| hit@5 | 91% | 91% | n/a |
| recall@1 | 49% | 76% | 76% |
| recall@3 | 75% | 89% | 89% |
| recall@5 | 89% | 89% | n/a |
| mrr | 0.71 | 0.87 | 0.87 |

False refusals: 3% | correct refusals (retrieval level): 25%

## Retrieval by category

| Category | View | Scored | Hit@1 | Hit@3 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|---|---|---|
| direct | vector | 12 | 67% | 92% | 92% | 100% | 0.80 |
| direct | reranked | 12 | 92% | 100% | 100% | 100% | 0.94 |
| direct | production | 12 | 92% | 100% | 100% | n/a | 0.94 |
| paraphrased | vector | 12 | 33% | 67% | 67% | 83% | 0.52 |
| paraphrased | reranked | 12 | 83% | 83% | 83% | 83% | 0.83 |
| paraphrased | production | 12 | 83% | 83% | 83% | n/a | 0.83 |
| multi_passage | vector | 8 | 88% | 88% | 62% | 81% | 0.88 |
| multi_passage | reranked | 8 | 75% | 88% | 81% | 81% | 0.81 |
| multi_passage | production | 8 | 75% | 88% | 81% | n/a | 0.81 |

## Success and refusals by category

| Category | Questions | Evaluated without error | False refusals | Correct refusals |
|---|---|---|---|---|
| direct | 12 | 12/12 (100%) | 0/12 | - |
| paraphrased | 12 | 12/12 (100%) | 1/12 | - |
| multi_passage | 8 | 8/8 (100%) | 0/8 | - |
| unanswerable | 8 | 8/8 (100%) | - | 2/8 |
| **all** | 40 | 40/40 (100%) | 1/32 | 2/8 |

## Questions

| # | Question | Status |
|---|---|---|
| 1 | What batch size is used in the input pipeline? | scored |
| 2 | Which random seed is used to split the images into training and validation folders? | scored |
| 3 | What dropout rate is used in the MobileNetV2 classification head? | scored |
| 4 | How many layers of the MobileNetV2 base network are unfrozen for fine-tuning? | scored |
| 5 | What is the recall of the meningioma class for MobileNetV2 on the test set? | scored |
| 6 | Below what highest probability does the application show a warning? | scored |
| 7 | Which helpline is given for messages that suggest self-harm? | scored |
| 8 | How many previous messages does the AI model receive? | scored |
| 9 | How many hospitals are listed in the Find Care tab? | scored |
| 10 | What was the lowest validation loss reached during MobileNetV2 training? | scored |
| 11 | Which layer does Grad-CAM use for the fine-tuned MobileNetV2 model? | scored |
| 12 | How long did MobileNetV2 training take in total on the CPU? | scored |
| 13 | Why is it fine to image someone's head again and again while watching a growth? | scored |
| 14 | Why would training on ordinary snapshots help with diagnosing from medical pictures? | scored |
| 15 | Is the coloured overlay enough to trust that the answer is right? | scored |
| 16 | What goes wrong if every weight gets updated together right from the start? | scored |
| 17 | Which diagnosis does the stronger network hand out too freely? | scored |
| 18 | Did the chosen system memorise its practice examples somewhat? | scored |
| 19 | How did the authors discover their homemade model was just repeating one fixed reply? | scored |
| 20 | Does a patient's picture leave the computer when they talk to the helper? | scored |
| 21 | Why could the published scores look rosier than reality, given how the pictures were divided? | scored |
| 22 | What happens to the chat helper when there is no web connection? | scored |
| 23 | What did a medical centre have to show to make it into the directory? | scored |
| 24 | Why can't a visitor find a number to ring a particular surgeon? | scored |
| 25 | What emergency reply does a seizure message get, and was that safety behaviour confirmed in testing? | scored |
| 26 | At what confidence does the app warn the user, and why is that warning not a full answer to non-MRI uploads? | scored |
| 27 | How strong is the random rotation and zoom, and what caching mistake once stopped augmentation from varying? | scored |
| 28 | How do you switch on the AI assistant when running the project, and what happens if the online call fails? | scored |
| 29 | What input range was MobileNetV2 originally trained on, and what scaling inconsistency was found during development? | scored |
| 30 | Which specialists does the app suggest for a pituitary tumor, and how many test images of other classes were wrongly labelled as that tumor? | scored |
| 31 | Why were the heatmaps not scored numerically, and which network is proposed to make that possible? | scored |
| 32 | Why does the report use macro-averaged scores, and how did test macro F1 change between Run A and Run B? | scored |
| 33 | What sensitivity did human radiologists achieve on the same test images? | scored |
| 34 | What is the name and download link of the public MRI dataset used? | scored |
| 35 | What accuracy did EfficientNet reach on this dataset? | scored |
| 36 | What is the area under the ROC curve of the fine-tuned MobileNetV2? | scored |
| 37 | How long does it take to generate one Grad-CAM heatmap? | scored |
| 38 | How much RAM and which processor model did the training laptop have? | scored |
| 39 | Which version of TensorFlow was used? | scored |
| 40 | What consultation fee does Sarvodaya Hospital charge? | scored |
