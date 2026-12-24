# Which encoder finds the right passage?

**Dense retrieval for question answering: off-the-shelf encoders, fine-tuning, re-ranking and semantic chunking, measured on the same 2,000 questions.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-5.4-FFB000)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

Every question comes with its own list of Wikipedia passages (27 on average) and exactly one is marked as the right one. The task is to put that one on top. We start from three pre-trained encoders and add one idea at a time, to see which one is worth its cost.

![Mean reciprocal rank by system](docs/img/mrr-by-system.png)

> **Part 1 of 2.** The rankings produced here are the input of [RAG_LoRA_and_Distillation](https://github.com/MashaUP/RAG_LoRA_and_Distillation), where small language models turn the retrieved passages into answers.

## What we found

- **Fine-tuning is the step that matters.** Training MiniLM on 6,800 questions moves MRR from 0.609 to 0.733 with the very same model size.
- **A re-ranker helps a weak retriever and hurts a good one.** The MS MARCO cross-encoder adds 0.107 MRR on top of the stock MiniLM, but takes away 0.014 from the fine-tuned one, probably because a general re-ranker overrides what the encoder learned in domain.
- **The loss counts more than the backbone.** With in-batch negatives (MNRL) DistilBERT reaches 0.723; with triplet loss it stops at 0.700.
- **Semantic chunking keeps the score and changes what you get.** Merging similar adjacent sentences gives the same MRR, but the top chunk covers only 46% of the words of the original answer passage.

## Results

Test set, 2,000 questions. Numbers from Table 1 of the [report](Better_Than_C-3PO-Report.pdf).

| System | Hit@1 | Hit@3 | Hit@5 | MRR |
|:--|--:|--:|--:|--:|
| DistilBERT | 0.1765 | 0.4435 | 0.6045 | 0.3657 |
| all-MiniLM-L6-v2 | 0.4480 | 0.7165 | 0.8080 | 0.6093 |
| bge-small-en-v1.5 | 0.4800 | 0.7830 | 0.8690 | 0.6485 |
| DistilBERT + triplet loss | 0.5630 | 0.8020 | 0.8830 | 0.7001 |
| DistilBERT + MNRL | 0.5925 | 0.8170 | 0.9015 | 0.7230 |
| **MiniLM + MNRL** | **0.5995** | 0.8370 | **0.9120** | 0.7326 |
| Cross-encoder over stock MiniLM | 0.5900 | 0.8100 | 0.8770 | 0.7164 |
| Cross-encoder over tuned MiniLM | 0.5910 | 0.8130 | 0.8795 | 0.7186 |
| MiniLM + MNRL + semantic chunking | **0.5995** | **0.8400** | **0.9120** | **0.7335** |

The outputs saved in the notebook come from a later run than the report. The ranking of the ideas is the same; single scores move by up to 0.02.

## How it works

| Step | Choice |
|:--|:--|
| Similarity | Cosine; Euclidean and angular distance are compared in section A1 |
| Fine-tuning | Up to 10 epochs, batch 8, learning rate 2e-5, early stopping, 5 random negatives per question |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` on the first 20 passages of the bi-encoder |
| Semantic chunking | Adjacent sentences are merged when their similarity is above 0.55 |

## Find your way around

| Path | Content |
|:--|:--|
| [`src/main.ipynb`](src/main.ipynb) | The whole study, one section per requirement (B1, B2, A1 to A6), plots and blind predictions |
| [`output/json/`](output/json) | One ranking per question, for the test and the blind set: `{"question_id": [candidate indices, best first]}` |
| [`output/images/`](output/images) | Every chart of the report, as PDF |
| [`Better_Than_C-3PO-Report.pdf`](Better_Than_C-3PO-Report.pdf) | Method, results and discussion |

File names follow `Better_Than_C-3PO-<test|blind>-<system>.jsonl`, for example `...-test-distilbert-triplet.jsonl`.

## Run it again

The notebook downloads the dataset ([sapienzanlp-course-materials/hw-mnlp-2026](https://huggingface.co/datasets/sapienzanlp-course-materials/hw-mnlp-2026)) and the models from Hugging Face, trains the encoders and writes everything to `output/`. The saved run took 1 h 07 min on a CUDA GPU.

```bash
git clone https://github.com/MashaUP/Dense_Retrieval_For_Question_Answering.git
cd Dense_Retrieval_For_Question_Answering
pdm install            # Windows (CUDA) and macOS: the lock file pins a PyTorch nightly
```

Then open `src/main.ipynb` with the kernel of the new `.venv` and run it from top to bottom. On Linux install a stable PyTorch first, then the packages listed in [`pyproject.toml`](pyproject.toml).

## Limits

- Negatives are sampled at random. Mining hard ones is the first thing we would try next.
- The cross-encoder is used as it is: fine-tuning it on the same data may well reverse the second finding.
- One dataset, English only.

## Authors

[Luca Zualdi](https://github.com/Zunza5) and [Andrea Masciarelli](https://github.com/MashaUP), group *Better Than C-3PO*, for the Multilingual Natural Language Processing course at Sapienza University of Rome, 2026.

Code under the [MIT license](LICENSE). The dataset belongs to the course and is not included.
