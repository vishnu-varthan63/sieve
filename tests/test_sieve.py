"""Regression tests for Sieve benchmarking, CV, bootstrap CIs, ablations, and SVG plots."""

from sieve.runner import render_markdown_report, run_all_benchmarks, write_reports


def test_benchmark_suite_cv_bootstrap_and_ablation(tmp_path):
    report = run_all_benchmarks()
    assert len(report.results) == 6
    assert len(report.ablations) == 4
    assert report.significance_p_value is not None
    assert report.significance_p_value < 0.05

    by_name = {r.method_name: r for r in report.results}
    assert by_name["hybrid-sublinear-rerank"].mrr_at_3 > by_name["lexical-jaccard"].mrr_at_3
    assert len(report.weight_grid) == 6
    assert len(report.confusion_matrix) == 4
    mlp = by_name["mlp-64x32"]
    assert mlp.macro_f1 >= 0.85
    assert mlp.cv_macro_f1_mean is not None and mlp.cv_macro_f1_mean >= 0.84
    assert mlp.ci_95_low is not None and mlp.ci_95_high is not None and mlp.ci_95_low <= mlp.ci_95_high

    out_dir = tmp_path / "reports"
    json_path, md_path = write_reports(report, out_dir)
    assert json_path.exists()
    assert md_path.exists()
    assert (tmp_path / "assets" / "pareto_frontier.svg").exists()
    md = render_markdown_report(report)
    assert "Feature Ablation" in md
