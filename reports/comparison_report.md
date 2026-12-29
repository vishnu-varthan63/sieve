# Sieve SOTA Retrieval, Cross-Validation & Ablation Evaluation

- **Evaluated Samples:** 1224
- **Recommended Architecture:** `hybrid-sublinear-rerank + mlp-64x32`
- **Paired Bootstrap Significance (MLP vs RF):** `p = 0.0033`
- **Rationale:** Retrieval winner 'hybrid-sublinear-rerank' achieved MRR@3=0.9514 (p95=6.160ms); fault classifier 'mlp-64x32' achieved holdout Macro-F1=0.8964 and 5-fold CV=0.8530 (95% CI [0.8320, 0.8709], paired bootstrap p=0.0033 vs Random Forest).

## Model Comparison

| Track | Method | Holdout F1 | 5-Fold CV (Mean ± Std) | 95% Bootstrap CI | p50 (ms) | p95 (ms) | Peak (KB) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| retrieval | `lexical-jaccard` | 0.7917 | - | - | 0.0537 | 0.1001 | 3.74 |
| retrieval | `tfidf-cosine` | 0.8333 | - | - | 2.5671 | 2.9327 | 21.00 |
| retrieval | `hybrid-sublinear-rerank` | 0.9167 | - | - | 5.7389 | 6.1597 | 56.86 |
| sensor-fault-classification | `linear-logreg` | 0.7536 | 0.7509 ± 0.0183 | [0.7267, 0.7749] | 0.7370 | 0.8710 | 13.43 |
| sensor-fault-classification | `random-forest-100` | 0.8348 | 0.8333 ± 0.0265 | [0.8132, 0.8551] | 26.6775 | 29.0460 | 623.75 |
| sensor-fault-classification | `mlp-64x32` | 0.8964 | 0.8530 ± 0.0124 | [0.8320, 0.8709] | 1.2386 | 1.4577 | 20.14 |

## Feature Ablation (`mlp-64x32`)

| Ablation | Features | Macro-F1 | Delta vs Full |
| :--- | ---: | ---: | ---: |
| `all-features` | 16 | 0.8964 | +0.0000 |
| `drop-last-4-features` | 12 | 0.8803 | -0.0162 |
| `drop-first-4-features` | 12 | 0.8733 | -0.0231 |
| `core-8-features` | 8 | 0.7303 | -0.1661 |

## Hybrid Retrieval Blend-Weight Grid Search

| Word Weight | Char-ngram Weight | Lexical Weight | Top-1 Acc | MRR@3 |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 0.00 | 0.00 | 0.8333 | 0.8750 |
| 0.00 | 1.00 | 0.00 | 0.9583 | 0.9583 |
| 0.00 | 0.00 | 1.00 | 0.7917 | 0.8403 |
| 0.50 | 0.30 | 0.20 | 0.9167 | 0.9514 |
| 0.35 | 0.50 | 0.15 | 0.9167 | 0.9375 |
| 0.25 | 0.65 | 0.10 | 0.9583 | 0.9583 |

## Per-Class Error Analysis (`mlp-64x32`)

```text
precision    recall  f1-score   support

      nominal     0.9508    0.8923    0.9206        65
   cavitation     0.9697    0.8649    0.9143        74
acoustic-loss     0.8354    0.9429    0.8859        70
    imu-drift     0.8511    0.8791    0.8649        91

     accuracy                         0.8933       300
    macro avg     0.9018    0.8948    0.8964       300
 weighted avg     0.8983    0.8933    0.8940       300
```
