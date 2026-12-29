"""SVG Pareto frontier visualization: Accuracy/Macro-F1 vs p95 Inference Latency."""

from pathlib import Path

from sieve.schemas import MethodBenchmarkResult


def render_pareto_svg(results: list[MethodBenchmarkResult], out_path: Path) -> Path:
    """Render SVG scatter plot of p95 latency vs Macro-F1 across benchmarked fault classifiers."""
    cls_rows = [r for r in results if r.track == "sensor-fault-classification"]
    w, h = 720, 260
    pad_l, pad_r, pad_t, pad_b = 58, 30, 36, 40
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_lat = max((r.p95_latency_ms for r in cls_rows), default=10.0) * 1.12
    min_f1, max_f1 = 0.70, 0.96
    colors = ["#f59e0b", "#ef4444", "#22c55e", "#38bdf8"]

    circles = []
    for idx, row in enumerate(cls_rows):
        cx = pad_l + (row.p95_latency_ms / max(max_lat, 1e-6)) * pw
        cy = pad_t + ph - ((row.macro_f1 - min_f1) / (max_f1 - min_f1)) * ph
        col = colors[idx % len(colors)]
        label_x = min(cx + 10, w - 165)
        circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{col}" stroke="#f8fafc" stroke-width="1.5"/>'
            f'<text x="{label_x:.1f}" y="{cy + 4:.1f}" fill="#e2e8f0" font-family="Segoe UI, Arial" font-size="11">'
            f'{row.method_name} ({row.macro_f1:.3f} F1 @ {row.p95_latency_ms:.2f}ms)</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="100%" height="100%" fill="#0f172a" rx="8"/>
  <text x="{pad_l}" y="22" fill="#f8fafc" font-family="Segoe UI, Arial" font-size="13" font-weight="bold">Sensor-Fault Classifier Pareto Frontier: Macro-F1 vs p95 Latency (Top-Left is Best)</text>
  <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>
  {''.join(circles)}
  <text x="{pad_l}" y="{h - 12}" fill="#94a3b8" font-family="Segoe UI, Arial" font-size="11">X-axis: p95 Latency (0 to {max_lat:.1f} ms) | Y-axis: Macro-F1 ({min_f1:.2f} to {max_f1:.2f})</text>
</svg>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return out_path
