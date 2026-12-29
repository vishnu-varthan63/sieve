# Sieve SOTA Retrieval, Cross-Validation & Ablation Evaluation

- **Evaluated Samples:** 1212
- **Recommended Architecture:** `lexical-jaccard + mlp-64x32`
- **Paired Bootstrap Significance (MLP vs RF):** `p = 0.0033`
- **Rationale:** Retrieval winner 'lexical-jaccard' achieved MRR@3=1.0000 (p95=0.132ms); fault classifier 'mlp-64x32' achieved holdout Macro-F1=0.8964 and 5-fold CV=0.8530 (95% CI [0.8320, 0.8709], paired bootstrap p=0.0033 vs Random Forest).

## Model Comparison

| Track | Method | Holdout F1 | 5-Fold CV (Mean ± Std) | 95% Bootstrap CI | p50 (ms) | p95 (ms) | Peak (KB) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| retrieval | `lexical-jaccard` | 1.0000 | - | - | 0.0591 | 0.1320 | 3.23 |
| retrieval | `tfidf-cosine` | 1.0000 | - | - | 2.6682 | 2.9091 | 18.47 |
| retrieval | `hybrid-sublinear-rerank` | 1.0000 | - | - | 5.7027 | 6.0668 | 56.37 |
| sensor-fault-classification | `linear-logreg` | 0.7536 | 0.7509 ± 0.0183 | [0.7267, 0.7749] | 0.7393 | 0.9265 | 13.52 |
| sensor-fault-classification | `random-forest-100` | 0.8348 | 0.8333 ± 0.0265 | [0.8132, 0.8551] | 27.0752 | 31.0520 | 626.65 |
| sensor-fault-classification | `mlp-64x32` | 0.8964 | 0.8530 ± 0.0124 | [0.8320, 0.8709] | 1.2093 | 1.3369 | 20.28 |

## Feature Ablation (`mlp-64x32`)

| Ablation | Features | Macro-F1 | Delta vs Full |
| :--- | ---: | ---: | ---: |
| `all-features` | 16 | 0.8964 | +0.0000 |
| `drop-last-4-features` | 12 | 0.8803 | -0.0162 |
| `drop-first-4-features` | 12 | 0.8733 | -0.0231 |
| `core-8-features` | 8 | 0.7303 | -0.1661 |
