# Sieve — SOTA Retrieval, Cross-Validation & Ablation Harness

**Sieve** is a statistically rigorous algorithm benchmarking and technical-comparison framework evaluating candidate **retrieval strategies** and **multi-sensor fault classifiers** across holdout accuracy, **5-fold stratified cross-validation**, **95% bootstrap confidence intervals**, **paired bootstrap significance tests**, **feature ablations**, percentile latency (`p50`/`p95`), and peak memory (`tracemalloc`).

## Architecture

```mermaid
flowchart LR
    A["Benchmark Datasets<br/>(Retrieval + 1,200-Sample Fault Data)"] --> B["5-Fold Stratified CV & Holdout Runner"]
    B --> C["Bootstrap 95% CI & Paired Significance Test"]
    B --> D["Feature Ablation Engine"]
    C --> E["Pareto Frontier SVG + Markdown/JSON Reports"]
    D --> E
```

## Pareto Frontier (Macro-F1 vs p95 Latency)

![Classifier Pareto Frontier](assets/pareto_frontier.svg)

## Module Breakdown

| Module | Responsibility |
| :--- | :--- |
| `src/sieve/datasets.py` | Deterministic 12-query operational retrieval corpus and 1,200-sample 4-class noisy sensor-fault dataset (`900` train / `300` test). |
| `src/sieve/strategies.py` | Retrieval (`lexical-jaccard`, `tfidf-cosine`, `hybrid-sublinear-rerank`) and classification (`linear-logreg`, `random-forest-100`, `mlp-64x32`) candidates. |
| `src/sieve/stats.py` | `evaluate_stratified_kfold`, `bootstrap_macro_f1_ci` (`400` resamples), and one-sided `paired_bootstrap_p_value` (`600` resamples). |
| `src/sieve/ablation.py` | `run_feature_ablation` quantifying Macro-F1 sensitivity across feature subsets. |
| `src/sieve/visualize.py` | Dependency-free SVG Pareto scatter plot (`assets/pareto_frontier.svg`). |
| `src/sieve/runner.py` & `cli.py` | Orchestrates all benchmarks, selects optimal architectures, and exports [reports/comparison_report.md](reports/comparison_report.md) & `.json`. |

## Observed Benchmark Results (`1,212` Evaluated Samples)

### 1. Model Comparison & Statistical Significance
| Track | Method | Holdout F1 | 5-Fold CV (Mean ± Std) | 95% Bootstrap CI | p50 (ms) | p95 (ms) | Peak (KB) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| retrieval | `lexical-jaccard` | `1.0000` | - | - | `0.0591` | `0.1320` | `3.23` |
| retrieval | `tfidf-cosine` | `1.0000` | - | - | `2.6682` | `2.9091` | `18.47` |
| retrieval | `hybrid-sublinear-rerank` | `1.0000` | - | - | `5.7027` | `6.0668` | `56.37` |
| sensor-fault-classification | `linear-logreg` | `0.7536` | `0.7509 ± 0.0183` | `[0.7267, 0.7749]` | `0.7393` | `0.9265` | `13.52` |
| sensor-fault-classification | `random-forest-100` | `0.8348` | `0.8333 ± 0.0265` | `[0.8132, 0.8551]` | `27.0752` | `31.0520` | `626.65` |
| sensor-fault-classification | **`mlp-64x32`** | **`0.8964`** | **`0.8530 ± 0.0124`** | **`[0.8320, 0.8709]`** | `1.2093` | **`1.3369`** | **`20.28`** |

* **Paired Bootstrap Significance (`mlp-64x32` vs `random-forest-100`):** **`p = 0.0033`** (statistically significant improvement), while running **~23x faster at p95** (`1.34 ms` vs `31.05 ms`) with **~31x lower peak memory** (`20.28 KB` vs `626.65 KB`).

### 2. Feature Ablation (`mlp-64x32`)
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
