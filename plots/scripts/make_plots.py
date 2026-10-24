#!/usr/bin/env python3
"""Build report-ready project figures from committed result JSON files.

No model, GPU, private data, or Python plotting package is required. SVG is written directly with
the standard library. When ImageMagick's ``convert`` is available, a matching PNG is also made.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

W, H = 1120, 700
LEFT, RIGHT, TOP, BOTTOM = 105, 45, 115, 92
PLOT_W, PLOT_H = W - LEFT - RIGHT, H - TOP - BOTTOM

INK = "#17243B"
MUTED = "#64748B"
GRID = "#DCE4EE"
PANEL = "#F6F8FB"
BLUE = "#2563EB"
TEAL = "#0D9488"
ORANGE = "#EA8C1B"
RED = "#DC4C64"
PURPLE = "#7C5CE0"
GRAY = "#94A3B8"
COLORS = [GRAY, BLUE, TEAL, ORANGE, PURPLE, RED]


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def esc(value) -> str:
    return html.escape(str(value), quote=True)


class SVG:
    def __init__(self, title: str, subtitle: str):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">',
            "<style>text{font-family:Inter,Arial,sans-serif}</style>",
            f'<rect width="{W}" height="{H}" fill="white"/>',
            f'<text x="{LEFT}" y="45" font-size="27" font-weight="700" fill="{INK}">{esc(title)}</text>',
            f'<text x="{LEFT}" y="75" font-size="15" fill="{MUTED}">{esc(subtitle)}</text>',
            f'<rect x="{LEFT}" y="{TOP}" width="{PLOT_W}" height="{PLOT_H}" rx="10" fill="{PANEL}"/>',
        ]

    def add(self, value: str):
        self.parts.append(value)

    def text(self, x, y, value, size=13, color=INK, anchor="start", weight=400, rotate=None):
        transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}"{transform}>{esc(value)}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{color}" stroke-width="{width}"{d}/>')

    def circle(self, x, y, radius, color, stroke="white", stroke_width=3):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" '
                 f'stroke="{stroke}" stroke-width="{stroke_width}"/>')

    def rect(self, x, y, width, height, color, radius=4, opacity=1):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
                 f'rx="{radius}" fill="{color}" opacity="{opacity}"/>')

    def finish(self, source="Recorded BFCL v4 results; higher accuracy is better") -> str:
        self.line(LEFT, H - 42, W - RIGHT, H - 42, "#E7ECF2")
        self.text(LEFT, H - 19, source, 11, MUTED)
        self.text(W - RIGHT, H - 19, "CS 6501 · Tool Selection", 11, MUTED, "end", 600)
        self.parts.append("</svg>")
        return "\n".join(self.parts)


def nice_ticks(maximum: float, count=5) -> tuple[float, list[float]]:
    raw = max(maximum / count, 1e-9)
    power = 10 ** math.floor(math.log10(raw))
    fraction = raw / power
    step = (1 if fraction <= 1 else 2 if fraction <= 2 else 5 if fraction <= 5 else 10) * power
    ceiling = math.ceil(maximum / step) * step
    ticks = [i * step for i in range(int(round(ceiling / step)) + 1)]
    return ceiling, ticks


def axes(svg: SVG, x_ticks, y_ticks, x_map, y_map, x_label: str, y_label: str,
         x_format=str, y_format=str):
    for value in y_ticks:
        y = y_map(value)
        svg.line(LEFT, y, LEFT + PLOT_W, y)
        svg.text(LEFT - 14, y + 5, y_format(value), 12, MUTED, "end")
    for value in x_ticks:
        x = x_map(value)
        svg.text(x, TOP + PLOT_H + 27, x_format(value), 12, MUTED, "middle")
    svg.line(LEFT, TOP, LEFT, TOP + PLOT_H, "#AAB7C6", 1.2)
    svg.line(LEFT, TOP + PLOT_H, LEFT + PLOT_W, TOP + PLOT_H, "#AAB7C6", 1.2)
    svg.text(LEFT + PLOT_W / 2, H - 51, x_label, 13, INK, "middle", 600)
    svg.text(27, TOP + PLOT_H / 2, y_label, 13, INK, "middle", 600, -90)


def legend(svg: SVG, labels: list[str], colors: list[str], y=99):
    x = LEFT
    for label, color in zip(labels, colors):
        svg.rect(x, y - 11, 13, 13, color, 3)
        svg.text(x + 20, y, label, 12, MUTED)
        x += 28 + len(label) * 7.0


def write(svg: str, stem: str, out_dir: Path, png: bool):
    path = out_dir / f"{stem}.svg"
    path.write_text(svg)
    print(path.relative_to(ROOT))
    if png and shutil.which("convert"):
        png_path = out_dir / f"{stem}.png"
        result = subprocess.run(
            ["convert", "-density", "180", str(path), "-background", "white", "-alpha", "remove",
             "-resize", "1680x1050", str(png_path)],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print(png_path.relative_to(ROOT))
        else:
            print(f"warning: PNG conversion failed for {stem}: {result.stderr.strip()}")


def grouped_bar(stem: str, title: str, subtitle: str, categories: list[str],
                series: list[tuple[str, list[float], str]], out_dir: Path, png: bool,
                maximum=100, suffix="%", source="Recorded BFCL v4 results"):
    svg = SVG(title, subtitle)
    legend(svg, [name for name, _, _ in series], [color for _, _, color in series])
    y_ticks = list(range(0, maximum + 1, 20)) if maximum == 100 else nice_ticks(maximum)[1]
    ymax = maximum if maximum == 100 else nice_ticks(maximum)[0]
    y_map = lambda value: TOP + PLOT_H - (value / ymax) * PLOT_H
    centers = [LEFT + PLOT_W * (i + 0.5) / len(categories) for i in range(len(categories))]
    group_width = PLOT_W / len(categories) * 0.7
    bar_width = group_width / len(series)
    axes(svg, centers, y_ticks, lambda value: value, y_map, "", "Accuracy (%)" if suffix == "%" else "Errors",
         lambda x: categories[centers.index(x)], lambda y: f"{y:g}")
    for ci, center in enumerate(centers):
        start = center - group_width / 2
        for si, (_, values, color) in enumerate(series):
            value = values[ci]
            x = start + si * bar_width + 2
            y = y_map(value)
            svg.rect(x, y, bar_width - 4, TOP + PLOT_H - y, color, 4)
            svg.text(x + (bar_width - 4) / 2, y - 7, f"{value:.1f}{suffix}" if suffix else f"{value:g}",
                     10, INK, "middle", 600)
    write(svg.finish(source), stem, out_dir, png)


def main_accuracy(out_dir: Path, png: bool):
    specs = [
        ("0.8B base", "bfcl_base-0.8b.json", GRAY),
        ("0.8B v1", "bfcl_v1-r16-e2.json", BLUE),
        ("0.8B v1+v2", "bfcl_v12-r16-e2.json", TEAL),
        ("2B base", "bfcl_base-2b.json", ORANGE),
        ("4B base", "bfcl_base-4b.json", PURPLE),
        ("9B base", "bfcl_base-9b-fp8.json", RED),
    ]
    cats = ["Multiple", "Live Multiple", "Mean"]
    series = []
    for label, filename, color in specs:
        data = load(filename)
        values = [100 * data["categories"]["multiple"]["accuracy"],
                  100 * data["categories"]["live_multiple"]["accuracy"],
                  100 * data["mean_accuracy"]]
        series.append((label, values, color))
    grouped_bar("main_accuracy", "Specialization closes most of the accuracy gap",
                "Held-out BFCL Multiple and Live Multiple; category mean is unweighted",
                cats, series, out_dir, png)


def scatter_efficiency(out_dir: Path, png: bool, metric: str):
    specs = [
        ("0.8B base", "bfcl_base-0.8b.json", "base-0.8b", GRAY, 0, -15),
        ("0.8B v1", "bfcl_v1-r16-e2.json", "v1-r16-e3", BLUE, 8, -12),
        ("0.8B v1+v2", "bfcl_v12-r16-e2.json", "v1-r16-e3", TEAL, 8, 20),
        ("2B base", "bfcl_base-2b.json", "base-2b", ORANGE, 8, -10),
        ("4B base", "bfcl_base-4b.json", "base-4b", PURPLE, -8, -13),
        ("9B base", "bfcl_base-9b-fp8.json", "base-9b-fp8", RED, 8, 20),
    ]
    rows = []
    for label, acc_file, eff_name, color, dx, dy in specs:
        accuracy = 100 * load(acc_file)["mean_accuracy"]
        if metric == "latency":
            x = load(f"eff_vllm_{eff_name}.json")["latency_p50_s"]
        else:
            x = load(f"eff_hf_{eff_name}.json")["peak_gb"]
        rows.append((label, x, accuracy, color, dx, dy))

    if metric == "latency":
        title = "The specialized 0.8B model is fast and accurate"
        subtitle = "BFCL mean accuracy versus median single-request latency"
        xmax, ticks, xlabel = 1.6, [0, 0.4, 0.8, 1.2, 1.6], "Median latency (seconds) · lower is better"
        stem = "accuracy_vs_latency"
    else:
        title = "Specialization delivers accuracy with a small memory footprint"
        subtitle = "BFCL mean accuracy versus peak inference GPU memory"
        xmax, ticks, xlabel = 20, [0, 5, 10, 15, 20], "Peak GPU memory (GB) · lower is better"
        stem = "accuracy_vs_memory"
    svg = SVG(title, subtitle)
    x_map = lambda value: LEFT + value / xmax * PLOT_W
    ymin, ymax = 55, 90
    y_map = lambda value: TOP + PLOT_H - (value - ymin) / (ymax - ymin) * PLOT_H
    axes(svg, ticks, list(range(55, 91, 5)), x_map, y_map, xlabel, "BFCL mean accuracy (%)",
         lambda x: f"{x:g}", lambda y: f"{y:g}")
    for label, x, accuracy, color, dx, dy in rows:
        px, py = x_map(x), y_map(accuracy)
        svg.circle(px, py, 9, color)
        anchor = "end" if dx < 0 else "start"
        svg.text(px + dx, py + dy, label, 12, color, anchor, 650)
    note = "v1+v2 uses v1 efficiency: identical 0.8B architecture; v1 accuracy uses the 2-epoch run"
    write(svg.finish(note), stem, out_dir, png)


def data_efficiency(out_dir: Path, png: bool):
    runs = [
        (1000, "bfcl_v1-n1000-e3.json", "v1val_v1-n1000-e3.json"),
        (2500, "bfcl_v1-n2500-e3.json", "v1val_v1-n2500-e3.json"),
        (5277, "bfcl_v1-r16-e3.json", "v1val_v1-r16-e3.json"),
    ]
    xs = [r[0] for r in runs]
    bfcl = [100 * load(r[1])["mean_accuracy"] for r in runs]
    internal = [100 * load(r[2])["overall"]["exact"] for r in runs]
    svg = SVG("BFCL gains saturate early", "Three-epoch v1 runs; more data mainly improves synthetic validation")
    legend(svg, ["BFCL mean", "Internal validation"], [BLUE, TEAL])
    x_map = lambda value: LEFT + (value - 700) / (5500 - 700) * PLOT_W
    ymin, ymax = 75, 100
    y_map = lambda value: TOP + PLOT_H - (value - ymin) / (ymax - ymin) * PLOT_H
    axes(svg, xs, list(range(75, 101, 5)), x_map, y_map, "Training examples", "Accuracy (%)",
         lambda x: f"{x / 1000:g}K", lambda y: f"{y:g}")
    for values, color in [(bfcl, BLUE), (internal, TEAL)]:
        points = [(x_map(x), y_map(y)) for x, y in zip(xs, values)]
        svg.add('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in points) +
                f'" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round"/>')
        for (px, py), value in zip(points, values):
            svg.circle(px, py, 7, color)
            svg.text(px, py - 13, f"{value:.1f}%", 11, color, "middle", 650)
    write(svg.finish("Same LoRA configuration and 3 epochs across all points"),
          "data_efficiency", out_dir, png)


def error_comparison(out_dir: Path, png: bool):
    v1, v12 = load("bfcl_v1-r16-e2.json"), load("bfcl_v12-r16-e2.json")
    labels = ["Wrong values", "Wrong tool", "No call", "Multiple calls", "Missing args", "Extra args"]
    keys = ["wrong_values", "wrong_tool", "no_call", "multiple_calls", "missing_args", "extra_args"]
    def totals(data):
        return [sum(cat["errors"].get(key, 0) for cat in data["categories"].values()) for key in keys]
    ymax = max(totals(v1) + totals(v12)) * 1.12
    grouped_bar("error_comparison", "V2 changes the failure profile",
                "Primary BFCL errors across Multiple and Live Multiple",
                labels, [("v1", totals(v1), BLUE), ("v1+v2", totals(v12), TEAL)],
                out_dir, png, maximum=ymax, suffix="", source="Official BFCL checker error labels")


def transfer_accuracy(out_dir: Path, png: bool):
    cats = ["Parallel", "Parallel Multiple", "Irrelevance", "Live Irrelevance"]
    keys = ["parallel", "parallel_multiple", "irrelevance", "live_irrelevance"]
    specs = [
        ("0.8B base", "bfclx_base-0.8b.json", GRAY),
        ("0.8B v1", "bfclx_v1-r16-e3.json", BLUE),
        ("0.8B v1+v2", "bfclx_v12-r16-e2.json", TEAL),
    ]
    series = []
    for label, filename, color in specs:
        data = load(filename)
        series.append((label, [100 * data["categories"][key]["accuracy"] for key in keys], color))
    grouped_bar("transfer_accuracy", "V2 repairs abstention and parallel calling",
                "Transfer categories targeted by v2 synthetic examples",
                cats, series, out_dir, png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "plots")
    parser.add_argument("--no-png", action="store_true", help="write SVG only")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    png = not args.no_png

    main_accuracy(args.out_dir, png)
    scatter_efficiency(args.out_dir, png, "latency")
    scatter_efficiency(args.out_dir, png, "memory")
    data_efficiency(args.out_dir, png)
    error_comparison(args.out_dir, png)
    transfer_accuracy(args.out_dir, png)


if __name__ == "__main__":
    main()
