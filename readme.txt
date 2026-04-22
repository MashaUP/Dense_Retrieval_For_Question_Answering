================================================================================
README - JSONL FILES MAPPING
Group Name: Better_Than_C-3PO
================================================================================
All files start with "Better_Than_C-3PO-" and [test/blind] indicates the presence of two files for each model, one for the "test" set and one for the "blind" set.

[test/blind]-distilbert-baseline.jsonl: Ranking of the DistilBERT model.

[test/blind]-all-MiniLM-L6-v2-baseline.jsonl: Ranking of the MiniLM model.

[test/blind]-bge-small-en-v1.5-baseline.jsonl: Baseline ranking of the BGE-Small model.

[test/blind]-distilbert-mnrl.jsonl: DistilBERT fine-tuned with Multiple Negatives Ranking Loss (MNRL).

[test/blind]-all-MiniLM-L6-v2-mnrl.jsonl: MiniLM fine-tuned with MNRL.

[test/blind]-distilbert-triplet.jsonl: DistilBERT fine-tuned with Triplet Loss.

[test/blind]-distilbert-euclidean.jsonl: DistilBERT (MNRL) evaluated with Euclidean Distance.

[test/blind]-distilbert-angular.jsonl: DistilBERT (MNRL) evaluated with Angular Similarity.

[test/blind]-crossencoder-reranked_base.jsonl: Re-ranking via MS-MARCO Cross-Encoder applied to the baseline MiniLM.

[test/blind]-crossencoder-reranked_tuned.jsonl: Re-ranking via MS-MARCO Cross-Encoder applied to the fine-tuned MiniLM (MNRL).

[test/blind]-all-MiniLM-L6-v2-mnrl-semantic-chunking.jsonl: Semantic Chunking evaluated on the fine-tuned MiniLM (MNRL).

inference-times.json: Recorded inference times for efficiency analysis.