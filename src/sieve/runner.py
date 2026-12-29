"""Benchmark runner with 5-fold CV, bootstrap 95% CIs, ablations, and SVG Pareto plots."""

import time
import tracemalloc
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from sieve.ablation import run_feature_ablation
from sieve.datasets import RETRIEVAL_CORPUS, RETRIEVAL_QUERIES, load_sensor_fault_dataset
from sieve.optimizer import build_error_analysis, optimize_hybrid_weights
from sieve.schemas import AblationEntry, ComparisonReport, MethodBenchmarkResult, WeightGridEntry
from sieve.stats import evaluate_stratified_kfold, paired_bootstrap_p_value
from sieve.strategies import (
    HybridSublinearStrategy,
    LexicalJaccardStrategy,
    RetrievalStrategy,
    TfidfCosineStrategy,
    build_fault_classifiers,
)
from sieve.visualize import render_pareto_svg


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


def evaluate_fault_classification_suite(
    seed: int = 42,
) -> tuple[list[MethodBenchmarkResult], list[AblationEntry], float]:
    """Benchmark fault classifiers with 5-fold CV, bootstrap 95% CIs, and feature ablations."""
    X_train, X_test, y_train, y_test = load_sensor_fault_dataset(n_samples=1200, seed=seed)
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    results: list[MethodBenchmarkResult] = []
    preds_by_model: dict[str, np.ndarray] = {}
    models_by_name = dict(build_fault_classifiers(seed=seed))

    for name, clf in models_by_name.items():
        cv_summary = evaluate_stratified_kfold(name, clf, X_all, y_all, n_splits=5, seed=seed)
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

        pred_arr = np.asarray(preds, dtype=np.int64)
        preds_by_model[name] = pred_arr
        acc = round(float(accuracy_score(y_test, pred_arr)), 4)
        macro_f1 = round(float(f1_score(y_test, pred_arr, average="macro")), 4)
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
                cv_macro_f1_mean=cv_summary.cv_macro_f1_mean,
                cv_macro_f1_std=cv_summary.cv_macro_f1_std,
                ci_95_low=cv_summary.ci_95_low,
                ci_95_high=cv_summary.ci_95_high,
            )
        )

    p_val = paired_bootstrap_p_value(
        y_test, preds_by_model["mlp-64x32"], preds_by_model["random-forest-100"], seed=seed
    )
    ablations = [
        AblationEntry(
            ablation_name=a.ablation_name,
            feature_count=a.feature_count,
            macro_f1=a.macro_f1,
            delta_vs_full=a.delta_vs_full,
        )
        for a in run_feature_ablation(models_by_name["mlp-64x32"], X_train, X_test, y_train, y_test)
    ]
    cm, cls_summary = build_error_analysis(y_test, preds_by_model["mlp-64x32"])
    return results, ablations, p_val, cm, cls_summary


def run_all_benchmarks() -> ComparisonReport:
    """Execute retrieval + classification + CV/bootstrap + ablation + grid optimization."""
    retrieval_results = evaluate_retrieval_suite()
    fault_results, ablations, p_val, cm, cls_summary = evaluate_fault_classification_suite()
    weight_grid = [
        WeightGridEntry(
            w_word=g.w_word,
            w_char=g.w_char,
            w_lex=g.w_lex,
            top1_accuracy=g.top1_accuracy,
            mrr_at_3=g.mrr_at_3,
        )
        for g in optimize_hybrid_weights()
    ]
    all_results = retrieval_results + fault_results

    best_ret = max(retrieval_results, key=lambda r: (r.mrr_at_3, -r.p95_latency_ms))
    best_cls = max(fault_results, key=lambda r: (r.macro_f1, -r.p95_latency_ms))

    return ComparisonReport(
        suite_name="Sieve SOTA Retrieval, Cross-Validation & Ablation Evaluation",
        sample_count=len(RETRIEVAL_QUERIES) + 1200,
        results=all_results,
        ablations=ablations,
        weight_grid=weight_grid,
        confusion_matrix=cm,
        classification_summary=cls_summary,
        significance_p_value=p_val,
        recommended_architecture=f"{best_ret.method_name} + {best_cls.method_name}",
        rationale=(
            f"Retrieval winner '{best_ret.method_name}' achieved MRR@3={best_ret.mrr_at_3:.4f} "
            f"(p95={best_ret.p95_latency_ms:.3f}ms); fault classifier '{best_cls.method_name}' "
            f"achieved holdout Macro-F1={best_cls.macro_f1:.4f} and 5-fold CV={best_cls.cv_macro_f1_mean:.4f} "
            f"(95% CI [{best_cls.ci_95_low:.4f}, {best_cls.ci_95_high:.4f}], paired bootstrap p={p_val:.4f} vs Random Forest)."
        ),
    )


def render_markdown_report(report: ComparisonReport) -> str:
    """Format benchmark, CV/CI, and ablation results as structured Markdown."""
    lines = [
        f"# {report.suite_name}",
        "",
        f"- **Evaluated Samples:** {report.sample_count}",
        f"- **Recommended Architecture:** `{report.recommended_architecture}`",
        f"- **Paired Bootstrap Significance (MLP vs RF):** `p = {report.significance_p_value}`",
        f"- **Rationale:** {report.rationale}",
        "",
        "## Model Comparison",
        "",
        "| Track | Method | Holdout F1 | 5-Fold CV (Mean ± Std) | 95% Bootstrap CI | p50 (ms) | p95 (ms) | Peak (KB) |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for r in report.results:
        cv_str = (
            f"{r.cv_macro_f1_mean:.4f} ± {r.cv_macro_f1_std:.4f}"
            if r.cv_macro_f1_mean is not None
            else "-"
        )
        ci_str = f"[{r.ci_95_low:.4f}, {r.ci_95_high:.4f}]" if r.ci_95_low is not None else "-"
        lines.append(
            f"| {r.track} | `{r.method_name}` | {r.macro_f1:.4f} | {cv_str} | {ci_str} | "
            f"{r.p50_latency_ms:.4f} | {r.p95_latency_ms:.4f} | {r.peak_alloc_kb:.2f} |"
        )
    if report.ablations:
        lines.extend(
            [
                "",
                "## Feature Ablation (`mlp-64x32`)",
                "",
                "| Ablation | Features | Macro-F1 | Delta vs Full |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for a in report.ablations:
            lines.append(
                f"| `{a.ablation_name}` | {a.feature_count} | {a.macro_f1:.4f} | {a.delta_vs_full:+.4f} |"
            )
    if report.weight_grid:
        lines.extend(
            [
                "",
                "## Hybrid Retrieval Blend-Weight Grid Search",
                "",
                "| Word Weight | Char-ngram Weight | Lexical Weight | Top-1 Acc | MRR@3 |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for g in report.weight_grid:
            lines.append(
                f"| {g.w_word:.2f} | {g.w_char:.2f} | {g.w_lex:.2f} | {g.top1_accuracy:.4f} | {g.mrr_at_3:.4f} |"
            )
    if report.classification_summary:
        lines.extend(["", "## Per-Class Error Analysis (`mlp-64x32`)", "", "```text", report.classification_summary.strip(), "```"])
    return "\n".join(lines) + "\n"


def write_reports(report: ComparisonReport, output_dir: Path) -> tuple[Path, Path]:
    """Persist JSON, Markdown, and Pareto SVG artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparison_report.json"
    md_path = output_dir / "comparison_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    render_pareto_svg(report.results, output_dir.parent / "assets" / "pareto_frontier.svg")
    return json_path, md_path
