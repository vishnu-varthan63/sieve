"""CLI entrypoint for running Sieve benchmarks."""

import argparse
from pathlib import Path

from sieve.runner import render_markdown_report, run_all_benchmarks, write_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sieve algorithm benchmark suite.")
    parser.add_argument("--out", type=Path, default=Path("reports"), help="Output directory")
    args = parser.parse_args()

    report = run_all_benchmarks()
    json_path, md_path = write_reports(report, args.out)
    print(render_markdown_report(report))
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
