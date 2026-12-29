# Sieve SOTA Retrieval & Sensor-Fault Evaluation

- **Evaluated Samples:** 312
- **Recommended Architecture:** `lexical-jaccard + mlp-64x32`
- **Rationale:** Retrieval winner 'lexical-jaccard' achieved MRR@3=1.0000 (p95=0.089ms); fault classifier 'mlp-64x32' achieved Macro-F1=0.9015 (p95=1.389ms).

| Track | Method | Top-1 Acc | MRR@3 | Macro-F1 | p50 (ms) | p95 (ms) | Peak Alloc (KB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| retrieval | `lexical-jaccard` | 1.0000 | 1.0000 | 1.0000 | 0.0557 | 0.0891 | 3.21 |
| retrieval | `tfidf-cosine` | 1.0000 | 1.0000 | 1.0000 | 2.5617 | 3.2275 | 18.56 |
| retrieval | `hybrid-sublinear-rerank` | 1.0000 | 1.0000 | 1.0000 | 5.6575 | 6.2541 | 56.89 |
| sensor-fault-classification | `linear-logreg` | 0.7533 | 0.7533 | 0.7536 | 0.7893 | 1.2747 | 14.85 |
| sensor-fault-classification | `random-forest-100` | 0.8333 | 0.8333 | 0.8348 | 26.8936 | 29.6512 | 626.93 |
| sensor-fault-classification | `mlp-64x32` | 0.9000 | 0.9000 | 0.9015 | 1.2159 | 1.3892 | 20.91 |
