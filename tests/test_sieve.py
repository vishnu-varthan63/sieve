"""Regression tests for Sieve benchmarking and report generation."""

from sieve.runner import render_markdown_report, run_all_benchmarks, write_reports


def test_benchmark_suite_completes_and_ranks_hybrid_above_baseline(tmp_path):
    report = run_all_benchmarks()
    assert len(report.results) == 6
    by_name = {r.method_name: r for r in report.results}

    assert by_name["hybrid-sublinear-rerank"].mrr_at_3 >= by_name["lexical-jaccard"].mrr_at_3
    assert by_name["mlp-64x32"].macro_f1 >= 0.80

    json_path, md_path = write_reports(report, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    md = render_markdown_report(report)
    assert "Recommended Architecture" in md
