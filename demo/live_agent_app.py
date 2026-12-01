"""Benchmark-only Streamlit website for the ToolSel project."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolsel.demo_agent import LocalToolModel, default_model_path  # noqa: E402
from toolsel.demo_benchmark import (  # noqa: E402
    RECORDED_BASELINES,
    OpenRouterToolBaseline,
    benchmark_live_model,
    build_report,
    load_cases,
    load_recorded_baselines,
    run_cloud,
    run_local,
    select_evenly,
    summarize_live_model,
    write_report,
)
from toolsel.personal_tools import PERSONAL_TOOLS  # noqa: E402


BENCHMARK_PATH = REPO_ROOT / "demo" / "data" / "personal_eval.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
CLOUD_TARGET = "OpenRouter cloud · live and paid"
LARGER_TARGETS = {
    spec["label"]: baseline_id for baseline_id, spec in RECORDED_BASELINES.items()
}


st.set_page_config(page_title="ToolSel · Benchmark", page_icon="◉", layout="wide")
st.markdown(
    """
    <style>
    :root { --ink:#edf3ff; --muted:#9fb0ca; --line:#25344d; --cyan:#53d6d0; --blue:#7b9cff; }
    .stApp { background:
      radial-gradient(circle at 15% 0%, rgba(55,98,150,.20), transparent 35rem),
      radial-gradient(circle at 92% 12%, rgba(23,137,127,.14), transparent 30rem), #08111f; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #0b1627; border-right: 1px solid var(--line); }
    .block-container { max-width: 1180px; padding-top: 2.3rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
    p, li, label { font-size: 1rem; }
    .eyebrow { color: var(--cyan); font-size: .84rem; font-weight: 700; letter-spacing: .13em;
      text-transform: uppercase; margin-bottom: .55rem; }
    .hero-title { color: var(--ink); font-size: clamp(2.25rem, 5vw, 4.25rem); font-weight: 760;
      line-height: .98; letter-spacing: -.055em; margin: 0; max-width: 900px; }
    .hero-copy { color: var(--muted); font-size: 1.12rem; line-height: 1.65; max-width: 840px;
      margin: 1.1rem 0 1.4rem; }
    .status-row { display:flex; flex-wrap:wrap; gap:.65rem; margin:.4rem 0 2rem; }
    .status-pill { border:1px solid var(--line); border-radius:999px; padding:.42rem .72rem;
      color:#c9d5e8; background:rgba(14,29,48,.78); font-size:.88rem; }
    .status-pill strong { color:var(--ink); }
    .dot { display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.45rem; }
    .dot.good { background:#45d49b; box-shadow:0 0 9px rgba(69,212,155,.65); }
    .dot.warn { background:#f5b84c; }
    [data-testid="stMetricValue"] { font-size:1.35rem; }
    .stButton > button { min-height:2.7rem; border-radius:12px; border-color:#304563;
      background:#102039; color:#dce8fa; }
    .stButton > button:hover { border-color:var(--cyan); color:white; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _local_backend(model_path: str) -> LocalToolModel:
    return LocalToolModel(model_path)


def _format_accuracy(value) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _format_latency_ms(value) -> str:
    return "—" if value is None else f"{value / 1000:.2f}s"


def _render_recorded_comparison(selected_ids: list[str]) -> None:
    st.markdown("### Larger-model research comparison")
    st.caption(
        "Recorded, apples-to-apples BFCL results. Accuracy, latency, throughput, and memory "
        "come from committed result files. The live execution mode below separately loads the "
        "selected checkpoints only after you confirm and start a run."
    )
    if not selected_ids:
        st.info("Select one or more larger Qwen baselines in the sidebar to show this comparison.")
        return
    try:
        rows = load_recorded_baselines(RESULTS_DIR, selected_ids)
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Could not load recorded baseline results: {type(exc).__name__}: {exc}")
        return

    table = [
        {
            "Model": row["label"],
            "Role": row["role"],
            "BFCL main": _format_accuracy(row["main_accuracy"]),
            "Transfer macro": _format_accuracy(row["transfer_accuracy"]),
            "Median latency": f"{row['latency_p50_s']:.2f}s",
            "P90 latency": f"{row['latency_p90_s']:.2f}s",
            "Throughput": f"{row['requests_per_s']:.1f} req/s",
            "Peak memory": f"{row['peak_gb']:.2f} GB",
        }
        for row in rows
    ]
    st.dataframe(table, width="stretch", hide_index=True)

    local = rows[0]
    by_id = {row["id"]: row for row in rows}
    headline = st.columns(3)
    if "base-2b" in by_id:
        delta = 100 * (local["main_accuracy"] - by_id["base-2b"]["main_accuracy"])
        headline[0].metric(
            "BFCL main vs 2B",
            _format_accuracy(local["main_accuracy"]),
            f"{delta:+.1f} pp",
        )
    else:
        headline[0].metric("ToolSel BFCL main", _format_accuracy(local["main_accuracy"]))
    if "base-9b-fp8" in by_id:
        nine = by_id["base-9b-fp8"]
        headline[1].metric(
            "Median-latency advantage vs 9B",
            f"{nine['latency_p50_s'] / local['latency_p50_s']:.1f}×",
        )
        headline[2].metric(
            "Peak-memory advantage vs 9B",
            f"{nine['peak_gb'] / local['peak_gb']:.1f}×",
        )
    else:
        headline[1].metric("ToolSel median latency", f"{local['latency_p50_s']:.2f}s")
        headline[2].metric("ToolSel peak memory", f"{local['peak_gb']:.2f} GB")

    chart_rows = [
        {
            "Model": row["label"],
            "Model type": row["role"],
            "BFCL mean accuracy (%)": 100 * row["main_accuracy"],
            "Median latency (s)": row["latency_p50_s"],
            "Peak memory (GB)": row["peak_gb"],
        }
        for row in rows
    ]
    left, right = st.columns(2)
    with left:
        st.markdown("#### Accuracy versus latency")
        st.scatter_chart(
            chart_rows,
            x="Median latency (s)",
            y="BFCL mean accuracy (%)",
            color="Model type",
            height=320,
        )
    with right:
        st.markdown("#### Accuracy versus memory")
        st.scatter_chart(
            chart_rows,
            x="Peak memory (GB)",
            y="BFCL mean accuracy (%)",
            color="Model type",
            height=320,
        )
    st.caption(
        "BFCL main is the unweighted mean of Multiple (n=200) and Live Multiple (n=1,053). "
        "Transfer is the macro mean across nine categories (n=2,238). ToolSel v12 shares the "
        "recorded v1 efficiency measurement because both merged checkpoints have the same 0.8B "
        "architecture. The 9B latency run used FP8 serving; peak memory was measured in bf16."
    )


def _render_saved_report() -> None:
    saved_candidates = sorted(
        RESULTS_DIR.glob("demo_benchmark*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    explicit_report = st.session_state.get("benchmark_report")
    if explicit_report and Path(explicit_report).is_file():
        candidates = [Path(explicit_report)]
    elif st.session_state.get("benchmark_hide_saved", False):
        candidates = []
    else:
        candidates = saved_candidates
    if not candidates:
        st.info("Fresh benchmark ready. Configure the guarded run above and click Run.")
        st.caption(
            "OpenRouter calls are made only when that target is selected and separately approved. "
            "Saved reports were not deleted."
        )
        if saved_candidates and st.button("Show latest saved report"):
            st.session_state.benchmark_hide_saved = False
            st.rerun()
        return

    report_path = candidates[0]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    comparison = report.get("comparison")
    live_models = report.get("live_model_comparison") or []
    device = report.get("device", {})
    st.markdown(
        '<div class="status-row">'
        f'<span class="status-pill"><span class="dot good"></span><strong>Report</strong> · {report_path.name}</span>'
        f'<span class="status-pill"><span class="dot good"></span><strong>Hardware</strong> · {device.get("hardware", "unknown")}</span>'
        f'<span class="status-pill"><span class="dot good"></span><strong>Load time</strong> · {report.get("model_load_seconds", "—")}s</span>'
        f'<span class="status-pill"><span class="dot good"></span><strong>Warm-up</strong> · {report.get("warmup_seconds", "—")}s</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    if live_models:
        st.markdown("#### Live sequential model comparison")
        live_rows = []
        for model in live_models:
            summary = model.get("summary") or {}
            live_rows.append({
                "Model": model["label"],
                "Status": "failed" if model.get("error") else "complete",
                "Questions": summary.get("n", 0),
                "Task success": _format_accuracy(summary.get("success_accuracy")),
                "Median latency": _format_latency_ms(summary.get("latency_p50_ms")),
                "P90 latency": _format_latency_ms(summary.get("latency_p90_ms")),
                "Sequential throughput": (
                    "—"
                    if summary.get("sequential_requests_per_s") is None
                    else f"{summary['sequential_requests_per_s']:.2f} req/s"
                ),
                "Load time": (
                    "—"
                    if model.get("load_seconds") is None
                    else f"{model['load_seconds']:.2f}s"
                ),
                "Peak GPU memory": (
                    "—" if model.get("peak_gb") is None else f"{model['peak_gb']:.2f} GB"
                ),
            })
        st.dataframe(live_rows, width="stretch", hide_index=True)
        failures = [model for model in live_models if model.get("error")]
        if failures:
            with st.expander("Larger-model failures", expanded=True):
                for model in failures:
                    st.error(f"{model['label']}: {model['error']}")
        st.caption(
            "These rows were measured sequentially during this website run with the same "
            "application questions and Hugging Face backend. Models were unloaded between rows."
        )

    if comparison:
        display_rows = []
        for label, key in (
            ("Local only", "local_only"),
            ("Always cloud", "always_cloud"),
            ("Local-first cascade", "cascade"),
        ):
            summary = comparison[key]
            display_rows.append({
                "Strategy": label,
                "Questions": summary["n"],
                "Task success": _format_accuracy(summary.get("success_accuracy")),
                "Tool accuracy": _format_accuracy(summary.get("tool_accuracy")),
                "Median latency": _format_latency_ms(summary.get("latency_p50_ms")),
                "P90 latency": _format_latency_ms(summary.get("latency_p90_ms")),
                "API cost": "$" + f"{summary.get('total_api_cost_usd', 0):.6f}",
            })
        st.dataframe(display_rows, width="stretch", hide_index=True)
        cols = st.columns(3)
        cols[0].metric("Cloud calls avoided", comparison["cloud_calls_avoided"])
        cols[1].metric("Cascade cloud calls", comparison["cascade_cloud_calls"])
        cols[2].metric(
            "Measured API-cost reduction",
            _format_accuracy(comparison.get("api_cost_reduction")),
        )
        with st.expander("Per-question cascade decisions"):
            details = [
                {
                    "ID": row["id"],
                    "Expected": row["expected_route"],
                    "Used": row["source"],
                    "Correct": row["success"],
                    "Latency": _format_latency_ms(row.get("latency_ms")),
                    "API cost": (
                        "unreported"
                        if row.get("cost_usd") is None
                        else "$" + f"{row['cost_usd']:.6f}"
                    ),
                }
                for row in comparison["cascade_results"]
            ]
            st.dataframe(details, width="stretch", hide_index=True)
    else:
        local = report["local"]["summary"]
        cols = st.columns(3)
        cols[0].metric("Local task success", _format_accuracy(local.get("success_accuracy")))
        cols[1].metric(
            "Local median latency", _format_latency_ms(local.get("latency_p50_ms"))
        )
        cols[2].metric("Local API cost", "$0")
        st.info(
            "This report contains a local run only. Select OpenRouter for a live cloud comparison."
        )
    st.caption(
        "This 24-question application benchmark is separate from BFCL. Local API cost means no "
        "per-request vendor fee; hardware and electricity are not free."
    )


def _render_benchmark_page(
    model_path: str,
    cloud_model: str,
    cloud_selected: bool,
    selected_recorded: list[str],
    live_larger: bool,
) -> None:
    if st.session_state.pop("_benchmark_reset_pending", False):
        for key in (
            "benchmark_local_count",
            "benchmark_cloud_calls",
            "benchmark_cost_cap",
            "benchmark_cpu_confirmed",
            "benchmark_cloud_confirmed",
            "benchmark_larger_confirmed",
        ):
            st.session_state.pop(key, None)

    checkpoint_ready = Path(model_path).expanduser().exists()
    cloud_ready = cloud_selected and bool(os.environ.get("OPENROUTER_API_KEY"))
    st.markdown(
        '<div class="eyebrow">One benchmark website · two valid comparisons</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-title">How much model do you need to choose the right tool?</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-copy">Run the fine-tuned 0.8B model on held-out application questions, '
        'optionally compare it live with OpenRouter, and place it against recorded 2B, 4B, and '
        '9B Qwen baselines measured on the project’s full BFCL evaluation.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="status-row">'
        f'<span class="status-pill"><span class="dot {"good" if checkpoint_ready else "warn"}"></span><strong>Local checkpoint</strong> · {"ready" if checkpoint_ready else "not found"}</span>'
        f'<span class="status-pill"><span class="dot {"good" if cloud_ready else "warn"}"></span><strong>OpenRouter</strong> · {"selected and ready" if cloud_ready else ("key missing" if cloud_selected else "not selected")}</span>'
        f'<span class="status-pill"><span class="dot good"></span><strong>Larger baselines</strong> · {len(selected_recorded)} selected · {"live sequential" if live_larger else "recorded"}</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    _render_recorded_comparison(selected_recorded)
    st.divider()
    st.markdown("### Live held-out application benchmark")
    st.caption(
        "The local checkpoint, optional OpenRouter model, and any larger models selected for live "
        "execution receive the same selected subset of 24 held-out personal-tool questions."
    )
    all_cases = load_cases(BENCHMARK_PATH)
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False

    controls = st.columns(3) if cloud_selected else st.columns([1, 2])
    local_count = controls[0].slider(
        "Local questions",
        min_value=2,
        max_value=len(all_cases),
        value=len(all_cases) if has_gpu else 6,
        help="Questions are selected evenly across tool and cloud-fallback cases.",
        key="benchmark_local_count",
    )
    if cloud_selected:
        max_cloud_calls = min(10, local_count)
        if st.session_state.get("benchmark_cloud_calls", 2) > max_cloud_calls:
            st.session_state.benchmark_cloud_calls = max_cloud_calls
        cloud_calls = controls[1].number_input(
            "Paid OpenRouter calls",
            min_value=1,
            max_value=max_cloud_calls,
            value=min(2, local_count),
            step=1,
            help="Hard maximum number of paid requests.",
            key="benchmark_cloud_calls",
        )
        cost_cap = controls[2].number_input(
            "Reported-cost stop ($)",
            min_value=0.001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.3f",
            help="Stops later calls after reported accumulated cost reaches this value.",
            key="benchmark_cost_cap",
        )
    else:
        cloud_calls = 0
        cost_cap = 0.01
        controls[1].info(
            "OpenRouter is not selected. This run has no paid calls; selected larger models "
            "will follow the execution mode chosen in the sidebar."
        )

    if has_gpu:
        cpu_confirmed = True
        st.success("CUDA is available. Live latency will be measured on this GPU node.")
    else:
        st.warning(
            "CUDA is unavailable. A six-question CPU run takes roughly two minutes; all 24 "
            "questions take about seven minutes."
        )
        cpu_confirmed = st.checkbox(
            "I understand this benchmark will run slowly on CPU.",
            value=False,
            key="benchmark_cpu_confirmed",
        )

    if cloud_selected:
        if not cloud_ready:
            st.error(
                "OpenRouter is selected but OPENROUTER_API_KEY is not loaded. Source the key, "
                "restart Streamlit, or remove OpenRouter from Compare against."
            )
        cloud_confirmed = st.checkbox(
            f"I approve up to {cloud_calls} paid OpenRouter requests for this benchmark.",
            value=False,
            key="benchmark_cloud_confirmed",
        )
    else:
        cloud_confirmed = True
    if live_larger:
        if not has_gpu:
            st.error(
                "Live larger-model comparison requires CUDA. Run this website on a GPU node or "
                "switch Larger-model execution to recorded results only."
            )
        st.warning(
            "The selected larger checkpoints will be downloaded if needed, loaded one at a time "
            "in bf16, benchmarked, and unloaded. If 9B is selected, it requires roughly 19 GB."
        )
        larger_confirmed = st.checkbox(
            "I approve sequentially loading and running the selected larger models.",
            value=False,
            key="benchmark_larger_confirmed",
        )
    else:
        larger_confirmed = True
    if not checkpoint_ready:
        st.error(f"Merged checkpoint not found: {model_path}")

    can_run = (
        checkpoint_ready
        and cpu_confirmed
        and cloud_confirmed
        and larger_confirmed
        and (not cloud_selected or cloud_ready)
        and (not live_larger or has_gpu)
    )
    actions = st.columns([3, 1])
    run_clicked = actions[0].button(
        "Run benchmark now", type="primary", disabled=not can_run, width="stretch"
    )
    reset_clicked = actions[1].button(
        "Reset / start over",
        help="Hide the displayed report, clear the cached local model, and reset run controls.",
        width="stretch",
    )
    if reset_clicked:
        _local_backend.clear()
        st.session_state.pop("benchmark_report", None)
        st.session_state.benchmark_hide_saved = True
        st.session_state._benchmark_reset_pending = True
        st.rerun()

    if run_clicked:
        status = st.status("Preparing benchmark…", expanded=True)
        local = None
        try:
            cases = select_evenly(all_cases, int(local_count))
            if has_gpu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            local = _local_backend(model_path)
            status.write("Loading the local checkpoint…")
            load_started = time.perf_counter()
            local.load()
            if has_gpu:
                torch.cuda.synchronize()
            load_seconds = round(time.perf_counter() - load_started, 2)
            local_params_b = round(
                sum(parameter.numel() for parameter in local.model.parameters()) / 1e9,
                3,
            )
            local_weights_gb = (
                round(torch.cuda.memory_allocated() / 2**30, 2) if has_gpu else None
            )
            status.write("Running one unmeasured warm-up question…")
            warmup_started = time.perf_counter()
            local.generate(cases[0]["query"], PERSONAL_TOOLS)
            if has_gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            warmup_seconds = round(time.perf_counter() - warmup_started, 2)
            local_bar = st.progress(0.0, text="Starting local questions…")

            def local_update(index, total, row):
                outcome = "correct" if row["success"] else "incorrect"
                local_bar.progress(
                    index / total,
                    text=f"Local {index}/{total}: {row['id']} · {outcome}",
                )

            local_results = run_local(cases, local, on_result=local_update)
            if has_gpu:
                torch.cuda.synchronize()
            local_peak_gb = (
                round(torch.cuda.max_memory_allocated() / 2**30, 2) if has_gpu else None
            )
            local_live_result = {
                "id": "toolsel-v12-live",
                "label": "ToolSel 0.8B · local checkpoint",
                "model": model_path,
                "device": str(local.device),
                "hardware": (
                    torch.cuda.get_device_name(0) if has_gpu else str(local.device).upper()
                ),
                "params_b": local_params_b,
                "load_seconds": load_seconds,
                "warmup_seconds": warmup_seconds,
                "weights_gb": local_weights_gb,
                "peak_gb": local_peak_gb,
                "summary": summarize_live_model(local_results),
                "results": local_results,
                "error": None,
            }
            cloud_results = None
            stopped_reason = None
            if cloud_selected:
                cloud_cases = select_evenly(cases, int(cloud_calls))
                cloud_backend = OpenRouterToolBaseline(cloud_model, max_tokens=256)
                cloud_bar = st.progress(
                    0.0, text="Starting capped OpenRouter comparison…"
                )

                def cloud_update(index, total, row):
                    outcome = "correct" if row["success"] else "incorrect"
                    cloud_bar.progress(
                        index / total,
                        text=f"Cloud {index}/{total}: {row['id']} · {outcome}",
                    )

                cloud_results, stopped_reason = run_cloud(
                    cloud_cases,
                    cloud_backend,
                    max_calls=int(cloud_calls),
                    max_cost_usd=float(cost_cap),
                    on_result=cloud_update,
                )
            report = build_report(
                data=str(BENCHMARK_PATH.relative_to(REPO_ROOT)),
                local_model=model_path,
                cloud_model=cloud_model if cloud_selected else None,
                local_backend=local,
                cases=cases,
                local_results=local_results,
                cloud_results=cloud_results,
                cloud_stopped_reason=stopped_reason,
                load_seconds=load_seconds,
                warmup_seconds=warmup_seconds,
                max_cloud_calls=int(cloud_calls),
                max_cloud_cost_usd=float(cost_cap),
                cloud_max_tokens=256,
            )
            report["selected_recorded_baselines"] = selected_recorded
            report["larger_model_execution"] = (
                "live_sequential" if live_larger else "recorded_only"
            )
            live_model_results = [local_live_result]

            # Build the base report before releasing the local model because it reads
            # the backend's device metadata. Only one checkpoint remains resident.
            local.unload()
            local = None
            _local_backend.clear()

            if live_larger:
                for baseline_id in selected_recorded:
                    spec = RECORDED_BASELINES[baseline_id]
                    status.write(f"Loading {spec['label']} for its sequential live run…")
                    model_bar = st.progress(
                        0.0, text=f"Starting {spec['label']} questions…"
                    )

                    def larger_update(index, total, row, label=spec["label"]):
                        outcome = "correct" if row["success"] else "incorrect"
                        model_bar.progress(
                            index / total,
                            text=f"{label} {index}/{total}: {row['id']} · {outcome}",
                        )

                    try:
                        larger_result = benchmark_live_model(
                            model_id=baseline_id,
                            label=spec["label"],
                            model_path=spec["model_path"],
                            cases=cases,
                            on_result=larger_update,
                        )
                        live_model_results.append(larger_result)
                        status.write(
                            f"{spec['label']} complete: "
                            f"{_format_accuracy(larger_result['summary']['success_accuracy'])}, "
                            f"{_format_latency_ms(larger_result['summary']['latency_p50_ms'])} median."
                        )
                    except Exception as exc:
                        live_model_results.append({
                            "id": baseline_id,
                            "label": spec["label"],
                            "model": spec["model_path"],
                            "summary": {},
                            "load_seconds": None,
                            "warmup_seconds": None,
                            "weights_gb": None,
                            "peak_gb": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                        status.write(
                            f"{spec['label']} failed; continuing to the next model: "
                            f"{type(exc).__name__}: {exc}"
                        )
            report["live_model_comparison"] = live_model_results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = write_report(
                report,
                RESULTS_DIR / f"demo_benchmark_web_{timestamp}.json",
            )
            st.session_state.benchmark_report = str(output)
            st.session_state.benchmark_hide_saved = False
            status.update(label="Benchmark complete", state="complete", expanded=False)
            st.success(f"Saved {output.relative_to(REPO_ROOT)}")
        except Exception as exc:
            if local is not None:
                local.unload()
                _local_backend.clear()
            status.update(label="Benchmark failed", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")

    _render_saved_report()


model_default = default_model_path(REPO_ROOT)
with st.sidebar:
    st.markdown("### Benchmark settings")
    model_path = st.text_input(
        "Merged local checkpoint",
        value=str(model_default),
        help="Normally checkpoints/v12-r16-e2/merged.",
    )
    selected_targets = st.multiselect(
        "Compare against",
        options=[CLOUD_TARGET, *LARGER_TARGETS.keys()],
        default=list(LARGER_TARGETS.keys()),
        help=(
            "OpenRouter runs live and may cost money. Larger Qwen models always show committed "
            "BFCL results and can also be run live and sequentially."
        ),
    )
    cloud_selected = CLOUD_TARGET in selected_targets
    selected_recorded = [
        baseline_id
        for label, baseline_id in LARGER_TARGETS.items()
        if label in selected_targets
    ]
    if selected_recorded:
        larger_mode = st.radio(
            "Larger-model execution",
            ["Run live, sequentially", "Recorded results only"],
            index=0,
            help=(
                "Live mode loads each selected Qwen checkpoint on the visible GPU, runs the same "
                "application questions, records latency and peak memory, then unloads it."
            ),
        )
    else:
        larger_mode = "Recorded results only"
    live_larger = bool(selected_recorded) and larger_mode == "Run live, sequentially"
    cloud_model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
    if cloud_selected:
        cloud_model = st.text_input("OpenRouter model", value=cloud_model)
        if os.environ.get("OPENROUTER_API_KEY"):
            st.success("OpenRouter key loaded")
        else:
            st.warning("OPENROUTER_API_KEY is not loaded")
        st.caption("The API key is read from the environment; it is never shown or saved.")
    st.divider()
    st.markdown("### Guardrails")
    st.caption(
        "Live larger models run one at a time and require separate confirmation. OpenRouter calls "
        "also require confirmation and retain call, output-token, and reported-cost caps."
    )


_render_benchmark_page(
    model_path=model_path,
    cloud_model=cloud_model,
    cloud_selected=cloud_selected,
    selected_recorded=selected_recorded,
    live_larger=live_larger,
)
