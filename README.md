# Sieve — SOTA Retrieval & Sensor-Fault Benchmarking Harness

**Sieve** is a reproducible evaluation and technical-comparison harness for benchmarking candidate **retrieval algorithms** and **multi-sensor fault classifiers** across accuracy, ranking quality, percentile latency (`p50`/`p95`), and peak memory allocation (`tracemalloc`).

## Architecture

```mermaid
flowchart LR
    A["Deterministic Benchmark Suites<br/>(Retrieval Corpus + 4-Class Fault Data)"] --> B["Candidate Strategies<br/>(Jaccard, TF-IDF, Hybrid / LogReg, RF, MLP)"]
    B --> C["Profiler & Evaluator<br/>(Top-1, MRR@3, Macro-F1, p50/p95 ms, Peak KB)"]
    C --> D["Automated Comparison Reports<br/>(reports/comparison_report.md & .json)"]
```

## Module Breakdown

| Module | Responsibility |
| :--- | :--- |
| `src/sieve/datasets.py` | Deterministic 12-query operational retrieval suite and 1,200-sample noisy 4-class multi-sensor fault dataset (`900` train / `300` test split). |
| `src/sieve/strategies.py` | Candidate retrieval strategies (`lexical-jaccard`, `tfidf-cosine`, `hybrid-sublinear-rerank` combining word+char_wb n-grams + lexical overlap) and fault classifiers (`linear-logreg`, `random-forest-100`, `mlp-64x32`). |
| `src/sieve/runner.py` | Executes head-to-head evaluations with `time.perf_counter()` and `tracemalloc`, selects winning architectures, and writes Markdown/JSON reports. |
| `src/sieve/cli.py` | CLI entrypoint (`python -m sieve.cli --out reports`). |

## Observed Benchmark Results

Executed via `python -m sieve.cli --out reports` across **312 evaluated samples** (full artifacts committed in [reports/comparison_report.md](reports/comparison_report.md) and [reports/comparison_report.json](reports/comparison_report.json)):

| Track | Method | Top-1 Acc | MRR@3 | Macro-F1 | p50 (ms) | p95 (ms) | Peak Alloc (KB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| retrieval | `lexical-jaccard` | `1.0000` | `1.0000` | `1.0000` | `0.0557` | `0.0891` | `3.21` |
| retrieval | `tfidf-cosine` | `1.0000` | `1.0000` | `1.0000` | `2.5617` | `3.2275` | `18.56` |
| retrieval | `hybrid-sublinear-rerank` | `1.0000` | `1.0000` | `1.0000` | `5.6575` | `6.2541` | `56.89` |
| sensor-fault-classification | `linear-logreg` | `0.7533` | `0.7533` | `0.7536` | `0.7893` | `1.2747` | `14.85` |
| sensor-fault-classification | `random-forest-100` | `0.8333` | `0.8333` | `0.8348` | `26.8936` | `29.6512` | `626.93` |
| sensor-fault-classification | **`mlp-64x32`** | **`0.9000`** | **`0.9000`** | **`0.9015`** | `1.2159` | **`1.3892`** | `20.91` |

### Key Takeaways
* **`mlp-64x32`** achieved **`0.9015` Macro-F1** at **`1.39 ms` p95** latency—delivering a **+6.7 pts Macro-F1 gain** over `random-forest-100` (`0.8348`) while running **~21x faster** at p95 (`1.39 ms` vs `29.65 ms`) with **30x lower** inference memory (`20.91 KB` vs `626.93 KB`).
* Automated regression suite passes (`1/1` in `pytest -v`).

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python -m sieve.cli --out reports
```
