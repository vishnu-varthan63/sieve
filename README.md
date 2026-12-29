# Sieve

Reproducible **algorithm benchmarking and technical comparison harness** for evaluating retrieval pipelines and multi-sensor fault classifiers across accuracy, MRR@3, Macro-F1, p50/p95 latency, and peak memory allocation.

## Quick Start
```bash
pip install -e ".[dev]"
pytest -v
python -m sieve.cli --out reports
```
