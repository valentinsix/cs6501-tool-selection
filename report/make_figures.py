"""Figures for the final report, built from the committed results/*.json.

  uv run --python 3.12 --with matplotlib python report/make_figures.py

Writes PDF figures to report/figures/. No GPU or private data needed.
"""

from __future__ import annotations

import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# One color per model, fixed across every figure (reference categorical palette, light mode).
GRAY = "#8c8c8c"
MODELS = {
    "base-0.8b": ("0.8B untrained", GRAY),
    "v1-r16-e2-lr1e4": ("0.8B ours (v1)", "#257de0"),
    "v12-r16-e2": ("0.8B ours (v1+v2)", "#00b894"),
    "base-2b": ("2B untrained", "#f2a600"),
    "base-4b": ("4B untrained", "#6a4ce2"),
    "base-9b-fp8": ("9B untrained", "#f47230"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.6,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load(name):
    return json.load(open(RES / name))


def bfcl_mean(run):
    return 100 * load(f"bfcl_{run}.json")["mean_accuracy"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- accuracy vs efficiency
def fig_efficiency():
    # The fine-tuned models share the 0.8B architecture; latency/memory measured on v1-r16-e3.
    eff_run = {"base-0.8b": "base-0.8b", "v1-r16-e2-lr1e4": "v1-r16-e3",
               "v12-r16-e2": "v1-r16-e3", "base-2b": "base-2b", "base-4b": "base-4b",
               "base-9b-fp8": "base-9b-fp8"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    offsets = {"v1-r16-e2-lr1e4": (6, 2), "v12-r16-e2": (6, -10), "base-0.8b": (6, -3),
               "base-2b": (6, 4), "base-4b": (-4, -11), "base-9b-fp8": (-4, 6)}
    for ax, key, xlabel in [
        (axes[0], "latency", "Median single-request latency (s)"),
        (axes[1], "memory", "Peak GPU memory (GB)"),
    ]:
        for run, (label, color) in MODELS.items():
            e = eff_run[run]
            x = (load(f"eff_vllm_{e}.json") if key == "latency" else load(f"eff_hf_{e}.json"))
            x = x_value(x, key)
            y = bfcl_mean(run)
            ax.scatter(x, y, s=46, color=color, edgecolor="white", linewidth=1.2, zorder=3)
            dx, dy = offsets[run]
            if key == "memory" and run in ("base-4b", "base-9b-fp8"):
                dx, dy = (6, -3) if run == "base-4b" else (-6, 4)
            ha = "right" if dx < 0 else "left"
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.5, color=TEXT, ha=ha)
        ax.set_xlabel(xlabel)
        ax.set_xlim(left=0)
    axes[0].set_xlim(0, 1.75)
    axes[1].set_xlim(0, 23)
    axes[0].set_ylabel("BFCL mean accuracy (%)")
    axes[0].set_ylim(56, 90)
    fig.tight_layout()
    save(fig, "efficiency")


def x_value(d, key):
    if key == "latency":
        for k in ("latency_p50_s", "p50_s"):
            if k in d:
                return d[k]
        return d["latency"]["p50"]
    for k in ("peak_gb", "peak_memory_gb"):
        if k in d:
            return d[k]
    return d["memory"]["peak_gb"]


# ---------------------------------------------------------------- transfer categories
def fig_transfer():
    cats = [("parallel", "Parallel"), ("parallel_multiple", "Parallel\nmultiple"),
            ("irrelevance", "Irrelevance"), ("live_irrelevance", "Live\nirrelevance")]
    runs = ["base-0.8b", "v1-r16-e2-lr1e4", "v12-r16-e2", "base-9b-fp8"]
    fig, ax = plt.subplots(figsize=(6.8, 2.4))
    w = 0.2
    for i, run in enumerate(runs):
        label, color = MODELS[run]
        c = load(f"bfclx_{run}.json")["categories"]
        vals = [100 * c[k]["accuracy"] for k, _ in cats]
        xs = [j + (i - 1.5) * w for j in range(len(cats))]
        ax.bar(xs, vals, width=w - 0.02, color=color, label=label, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks(range(len(cats)), [n for _, n in cats])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=7.5)
    fig.tight_layout()
    save(fig, "transfer")


# ---------------------------------------------------------------- robustness to extra tools
def fig_robust():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    ks = [0, 4, 8, 16]
    for ax, kind, title in [(axes[0], "similar", "Similar extra tools"),
                            (axes[1], "random", "Random extra tools")]:
        for run, (label, color) in MODELS.items():
            ys = [bfcl_mean(run)] + [100 * load(f"robust_{run}_{kind}{k}.json")["mean_accuracy"]
                                     for k in ks[1:]]
            ax.plot(ks, ys, color=color, linewidth=2, marker="o", markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            if kind == "similar":
                nudge = {"base-2b": 3, "v1-r16-e2-lr1e4": -3}.get(run, 0)
                ax.annotate(label, (16, ys[-1]), xytext=(5, nudge), textcoords="offset points",
                            fontsize=7, va="center", color=TEXT)
        ax.set_title(title, fontsize=8.5, color=TEXT)
        ax.set_xticks(ks)
        ax.set_xlabel("Extra candidate tools added (K)")
    axes[0].set_ylabel("BFCL mean accuracy (%)")
    axes[0].set_xlim(-0.8, 25)
    axes[1].set_xlim(-0.8, 17)
    fig.tight_layout()
    save(fig, "robustness")


# ---------------------------------------------------------------- cascade
def fig_cascade():
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for run in ["v1-r16-e2-lr1e4", "v12-r16-e2"]:
        label, color = MODELS[run]
        d = load(f"cascade_{run}.json")
        pts = [p for p in d["curve"] if p["target_defer_pct"] <= 60]
        ax.plot([p["latency_mean_s"] for p in pts], [100 * p["accuracy"] for p in pts],
                color=color, linewidth=2, marker="o", markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.6, label=f"{label} $\\rightarrow$ 9B", zorder=3)
    ref = load("cascade_v1-r16-e2-lr1e4.json")["reference"]
    ax.scatter(ref["large_latency_s"], 100 * ref["large"], s=55, color=MODELS["base-9b-fp8"][1],
               edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate("9B alone", (ref["large_latency_s"], 100 * ref["large"]), xytext=(-4, -12),
                textcoords="offset points", ha="right", fontsize=7.5)
    p35 = next(p for p in load("cascade_v1-r16-e2-lr1e4.json")["curve"]
               if p["target_defer_pct"] == 35)
    ax.annotate("35% deferred", (p35["latency_mean_s"], 100 * p35["accuracy"]),
                xytext=(-6, 9), textcoords="offset points", ha="right", fontsize=7,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    ax.axhline(100 * ref["large"], color=TEXT2, linewidth=0.7, linestyle=(0, (3, 3)), zorder=1)
    ax.set_xlabel("Mean latency per request (s)")
    ax.set_ylabel("BFCL mean accuracy (%)")
    ax.set_xlim(0, 1.75)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "cascade")


# ---------------------------------------------------------------- error breakdown
def fig_errors():
    groups = [
        ("Wrong argument values", ["wrong_values", "wrong_type"], "#257de0"),
        ("Wrong tool", ["wrong_tool", "hallucinated_tool"], "#f47230"),
        ("No call (prose answer)", ["no_call"], "#00b894"),
        ("Wrong number of calls", ["multiple_calls"], "#f2a600"),
        ("Missing / extra args", ["missing_args", "extra_args"], "#ee7fac"),
    ]
    runs = list(MODELS)
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    for yi, run in enumerate(runs):
        c = collections.Counter(p.get("error") for p in load(f"bfcl_{run}.json")["predictions"]
                                if p.get("error"))
        left = 0
        for gi, (name, keys, color) in enumerate(groups):
            v = sum(c[k] for k in keys)
            ax.barh(yi, v, left=left, color=color, height=0.62, edgecolor="white",
                    linewidth=1.0, label=name if yi == 0 else None, zorder=2)
            left += v
        ax.text(left + 6, yi, f"{left}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(runs)), [MODELS[r][0] for r in runs])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Errors on BFCL Multiple + Live Multiple (of 1,253 questions)")
    ax.set_xlim(0, 590)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.42, 1.30), fontsize=7)
    fig.tight_layout()
    save(fig, "errors")


if __name__ == "__main__":
    fig_efficiency()
    fig_transfer()
    fig_robust()
    fig_cascade()
    fig_errors()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
