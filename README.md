# Sieve — SOTA Retrieval, Cross-Validation, Grid Optimizer & Ablation Harness

**Sieve** is a statistically rigorous algorithm benchmarking and comparison framework evaluating **paraphrased operational retrieval strategies** and **multi-sensor fault classifiers** across holdout metrics, **5-fold stratified cross-validation**, **95% bootstrap confidence intervals**, **paired bootstrap significance**, **blend-weight grid search**, **feature ablations**, **per-class error analysis**, latency (`p50`/`p95`), and peak memory (`tracemalloc`).

## Architecture

```mermaid
flowchart LR
    A["24 Paraphrased Queries + 1,200 Fault Samples"] --> B["5-Fold Stratified CV & Holdout Runner"]
    B --> C["Bootstrap 95% CI & Paired p-value"]
    B --> D["Feature Ablation + Blend-Weight Grid Search"]
    C --> E["Pareto SVG + Confusion Matrix + Markdown/JSON Reports"]
    D --> E
```

## Pareto Frontier (Macro-F1 vs p95 Latency)

![Classifier Pareto Frontier](assets/pareto_frontier.svg)

## Module Breakdown

| Module | Responsibility |
| :--- | :--- |
| `src/sieve/datasets.py` | 24 paraphrased/morphological operational retrieval queries and 1,200-sample 4-class noisy sensor-fault dataset (`900` train / `300` test). |
| `src/sieve/strategies.py` | Retrieval (`lexical-jaccard`, `tfidf-cosine`, `hybrid-sublinear-rerank`) and classification (`linear-logreg`, `random-forest-100`, `mlp-64x32`) candidates. |
| `src/sieve/stats.py` | `evaluate_stratified_kfold`, `bootstrap_macro_f1_ci`, and one-sided `paired_bootstrap_p_value`. |
| `src/sieve/ablation.py` | `run_feature_ablation` quantifying Macro-F1 sensitivity across sensor feature blocks. |
| `src/sieve/optimizer.py` | `optimize_hybrid_weights` grid search over `(w_word, w_char, w_lex)` and `build_error_analysis` (4x4 confusion matrix + per-class P/R/F1). |
| `src/sieve/visualize.py` | Dependency-free SVG Pareto scatter plot (`assets/pareto_frontier.svg`). |
| `src/sieve/runner.py` & `cli.py` | Orchestrates benchmarks and exports [reports/comparison_report.md](reports/comparison_report.md) & `.json`. |

## Observed Benchmark Results (`1,224` Evaluated Samples)

### 1. Model Comparison & Statistical Significance
| Track | Method | Holdout Acc/F1 | MRR@3 / 5-Fold CV | 95% Bootstrap CI | p50 (ms) | p95 (ms) | Peak (KB) |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| retrieval | `lexical-jaccard` | `0.7917` | `0.8403` MRR@3 | - | `0.1092` | `0.1730` | `3.74` |
| retrieval | `tfidf-cosine` | `0.8333` | `0.8750` MRR@3 | - | `2.9111` | `3.9355` | `17.22` |
| retrieval | **`hybrid-sublinear-rerank`** | **`0.9167`** | **`0.9514` MRR@3** | - | `5.8946` | `9.1521` | `52.04` |
| classification | `linear-logreg` | `0.7536` | `0.7509 ± 0.0183` | `[0.7267, 0.7749]` | `0.8066` | `1.0251` | `13.34` |
| classification | `random-forest-100` | `0.8348` | `0.8333 ± 0.0265` | `[0.8132, 0.8551]` | `26.2864` | `33.6999` | `623.60` |
| classification | **`mlp-64x32`** | **`0.8964`** | **`0.8530 ± 0.0124`** | **`[0.8320, 0.8709]`** | `1.2450` | **`2.3013`** | **`20.14`** |

* **Retrieval uplift:** `hybrid-sublinear-rerank` improved Top-1 accuracy by **+12.5 pts** over `lexical-jaccard` (`0.9167` vs `0.7917`); blend-weight grid search `(0.25, 0.65, 0.10)` pushed Top-1 & MRR@3 to **`0.9583`**.
* **Classification significance:** `mlp-64x32` beat `random-forest-100` with **`p = 0.0033`** (paired bootstrap), running **~14.6x faster at p95** with **~31x lower peak memory**.

### 2. Feature Ablation & Per-Class Error Analysis (`mlp-64x32`)
| Ablation | Features | Macro-F1 | Delta vs Full |
| :--- | ---: | ---: | ---: |
| `all-features` | `16` | `0.8964` | `+0.0000` |
| `drop-last-4-features` | `12` | `0.8803` | `-0.0162` |
| `drop-first-4-features` | `12` | `0.8733` | `-0.0231` |
| `core-8-features` | `8` | `0.7303` | `-0.1661` |

## Quickstart
```bash
pip install -e ".[dev]"
pytest -v
python -m sieve.cli --out reports
```
