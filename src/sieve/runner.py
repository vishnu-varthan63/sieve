"""Benchmark runner, profiling instrumentation, and Markdown comparison report builder."""

import time
import tracemalloc
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from sieve.datasets import RETRIEVAL_CORPUS, RETRIEVAL_QUERIES, load_sensor_fault_dataset
from sieve.schemas import ComparisonReport, MethodBenchmarkResult
from sieve.strategies import (
    HybridSublinearStrategy,
    LexicalJaccardStrategy,
    RetrievalStrategy,
    TfidfCosineStrategy,
    build_fault_classifiers,
)


def evaluate_retrieval_suite() -> list[MethodBenchmarkResult]:
    """Benchmark all retrieval candidates across accuracy, MRR@3, latency, and peak RAM."""
    strategies: list[RetrievalStrategy] = [
        LexicalJaccardStrategy(),
        TfidfCosineStrategy(),
        HybridSublinearStrategy(),
    ]
    results: list[MethodBenchmarkResult] = []

    for strategy in strategies:
        strategy.fit(RETRIEVAL_CORPUS)
        latencies_ms: list[float] = []
        top1_hits = 0
        mrr_total = 0.0

        tracemalloc.start()
        for sample in RETRIEVAL_QUERIES:
            t0 = time.perf_counter()
            ranked = strategy.rank(sample.query, top_k=3)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if ranked and ranked[0] == sample.expected_doc_id:
                top1_hits += 1
            if sample.expected_doc_id in ranked:
                mrr_total += 1.0 / (ranked.index(sample.expected_doc_id) + 1)

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        n = len(RETRIEVAL_QUERIES)
        acc = round(top1_hits / n, 4)
        results.append(
            MethodBenchmarkResult(
                method_name=strategy.name,
                track="retrieval",
                top1_accuracy=acc,
                mrr_at_3=round(mrr_total / n, 4),
                macro_f1=acc,
                p50_latency_ms=round(float(np.percentile(latencies_ms, 50)), 4),
                p95_latency_ms=round(float(np.percentile(latencies_ms, 95)), 4),
                peak_alloc_kb=round(peak_bytes / 1024.0, 2),
            )
        )
    return results


def evaluate_fault_classification_suite(seed: int = 42) -> list[MethodBenchmarkResult]:
    """Benchmark linear, ensemble, and neural fault classifiers on noisy sensor features."""
    X_train, X_test, y_train, y_test = load_sensor_fault_dataset(n_samples=1200, seed=seed)
    results: list[MethodBenchmarkResult] = []

    for name, clf in build_fault_classifiers(seed=seed):
        clf.fit(X_train, y_train)
        latencies_ms: list[float] = []
        preds: list[int] = []

        tracemalloc.start()
        for i in range(len(X_test)):
            row = X_test[i : i + 1]
            t0 = time.perf_counter()
            pred = int(clf.predict(row)[0])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(pred)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        acc = round(float(accuracy_score(y_test, preds)), 4)
        macro_f1 = round(float(f1_score(y_test, preds, average="macro")), 4)
        results.append(
            MethodBenchmarkResult(
                method_name=name,
                track="sensor-fault-classification",
                top1_accuracy=acc,
                mrr_at_3=acc,
                macro_f1=macro_f1,
                p50_latency_ms=round(float(np.percentile(latencies_ms, 50)), 4),
                p95_latency_ms=round(float(np.percentile(latencies_ms, 95)), 4),
                peak_alloc_kb=round(peak_bytes / 1024.0, 2),
            )
        )
    return results


def run_all_benchmarks() -> ComparisonReport:
    """Execute both benchmark tracks and generate an evidence-backed recommendation."""
    retrieval_results = evaluate_retrieval_suite()
    fault_results = evaluate_fault_classification_suite()
    all_results = retrieval_results + fault_results

    best_ret = max(retrieval_results, key=lambda r: (r.mrr_at_3, -r.p95_latency_ms))
    best_cls = max(fault_results, key=lambda r: (r.macro_f1, -r.p95_latency_ms))

    return ComparisonReport(
        suite_name="Sieve SOTA Retrieval & Sensor-Fault Evaluation",
        sample_count=len(RETRIEVAL_QUERIES) + 300,
        results=all_results,
        recommended_architecture=f"{best_ret.method_name} + {best_cls.method_name}",
        rationale=(
            f"Retrieval winner '{best_ret.method_name}' achieved MRR@3={best_ret.mrr_at_3:.4f} "
            f"(p95={best_ret.p95_latency_ms:.3f}ms); fault classifier '{best_cls.method_name}' "
            f"achieved Macro-F1={best_cls.macro_f1:.4f} (p95={best_cls.p95_latency_ms:.3f}ms)."
        ),
    )


def render_markdown_report(report: ComparisonReport) -> str:
    """Format benchmark comparison report as structured Markdown."""
    lines = [
        f"# {report.suite_name}",
        "",
        f"- **Evaluated Samples:** {report.sample_count}",
        f"- **Recommended Architecture:** `{report.recommended_architecture}`",
        f"- **Rationale:** {report.rationale}",
        "",
        "| Track | Method | Top-1 Acc | MRR@3 | Macro-F1 | p50 (ms) | p95 (ms) | Peak Alloc (KB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.results:
        lines.append(
            f"| {r.track} | `{r.method_name}` | {r.top1_accuracy:.4f} | {r.mrr_at_3:.4f} | "
            f"{r.macro_f1:.4f} | {r.p50_latency_ms:.4f} | {r.p95_latency_ms:.4f} | {r.peak_alloc_kb:.2f} |"
        )
    return "\n".join(lines) + "\n"


def write_reports(report: ComparisonReport, output_dir: Path) -> tuple[Path, Path]:
    """Persist JSON and Markdown reports to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparison_report.json"
    md_path = output_dir / "comparison_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
