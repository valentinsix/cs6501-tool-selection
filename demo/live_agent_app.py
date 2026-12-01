"""Streamlit proof-of-concept: local ToolSel router with optional cloud fallback."""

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

from toolsel.demo_agent import (  # noqa: E402
    DEMO_TOOLS,
    DemoAgent,
    LocalToolModel,
    OpenRouterFallback,
    default_model_path,
)
from toolsel.personal_tools import (  # noqa: E402
    PERSONAL_TOOLS,
    PersonalWorkspace,
    format_personal_answer,
)
from toolsel.demo_benchmark import (  # noqa: E402
    OpenRouterToolBaseline,
    build_report,
    load_cases,
    run_cloud,
    run_local,
    select_evenly,
    write_report,
)


WORKSPACE_PATH = REPO_ROOT / "demo" / "data" / "personal_workspace.json"
BENCHMARK_PATH = REPO_ROOT / "demo" / "data" / "personal_eval.jsonl"


st.set_page_config(page_title="ToolSel · Local Agent", page_icon="◉", layout="wide")

if "personal_workspace" not in st.session_state:
    st.session_state.personal_workspace = PersonalWorkspace.from_file(WORKSPACE_PATH)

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
      line-height: .98; letter-spacing: -.055em; margin: 0; max-width: 820px; }
    .hero-copy { color: var(--muted); font-size: 1.12rem; line-height: 1.65; max-width: 760px;
      margin: 1.1rem 0 1.4rem; }
    .status-row { display:flex; flex-wrap:wrap; gap:.65rem; margin:.4rem 0 2rem; }
    .status-pill { border:1px solid var(--line); border-radius:999px; padding:.42rem .72rem;
      color:#c9d5e8; background:rgba(14,29,48,.78); font-size:.88rem; }
    .status-pill strong { color:var(--ink); }
    .dot { display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.45rem; }
    .dot.good { background:#45d49b; box-shadow:0 0 9px rgba(69,212,155,.65); }
    .dot.warn { background:#f5b84c; }
    .route { display:inline-flex; align-items:center; border-radius:999px; padding:.28rem .62rem;
      font-size:.77rem; letter-spacing:.08em; font-weight:750; margin-bottom:.55rem; }
    .route-local { color:#8df4dc; background:rgba(24,132,112,.17); border:1px solid rgba(83,214,208,.38); }
    .route-cloud { color:#b9c8ff; background:rgba(73,94,180,.19); border:1px solid rgba(123,156,255,.38); }
    .route-off { color:#ffd59a; background:rgba(143,91,24,.18); border:1px solid rgba(245,184,76,.38); }
    .tool-card { border:1px solid var(--line); background:rgba(12,27,46,.82); border-radius:14px;
      padding:.85rem 1rem; margin:.5rem 0; }
    .tool-card code { color:#8de9e5; }
    [data-testid="stChatMessage"] { border: 1px solid rgba(37,52,77,.7); border-radius: 16px;
      background: rgba(10,23,40,.6); padding: .45rem .65rem; }
    [data-testid="stMetricValue"] { font-size:1.35rem; }
    .stButton > button { min-height:2.7rem; border-radius:12px; border-color:#304563;
      background:#102039; color:#dce8fa; }
    .stButton > button:hover { border-color:var(--cyan); color:white; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _route_badge(route: str) -> str:
    if route == "local":
        return '<span class="route route-local">LOCAL TOOL</span>'
    if route == "cloud":
        return '<span class="route route-cloud">CLOUD FALLBACK</span>'
    return '<span class="route route-off">UNAVAILABLE</span>'


@st.cache_resource(show_spinner=False)
def _local_backend(model_path: str) -> LocalToolModel:
    return LocalToolModel(model_path)


def _cloud_backend(enabled: bool, model: str):
    if not enabled or not os.environ.get("OPENROUTER_API_KEY"):
        return None
    return OpenRouterFallback(model=model)


def _render_trace(result: dict) -> None:
    st.markdown(_route_badge(result["route"]), unsafe_allow_html=True)
    st.markdown(result["answer"])
    cols = st.columns(3)
    cols[0].metric("Local routing", f"{result['local_latency_ms'] / 1000:.2f}s")
    cloud = result.get("cloud_latency_ms")
    cols[1].metric("Cloud", "—" if cloud is None else f"{cloud / 1000:.2f}s")
    cols[2].metric("Total", f"{result['total_latency_ms'] / 1000:.2f}s")
    with st.expander("Routing trace"):
        if result.get("fallback_reason"):
            st.caption(result["fallback_reason"])
        if result.get("calls"):
            st.markdown("**Validated tool call**")
            st.json(result["calls"])
        if result.get("tool_results"):
            st.markdown("**Validated tool result**")
            st.json(result["tool_results"])
        if result.get("model_output"):
            st.markdown("**Raw local model output**")
            st.code(result["model_output"], language="xml")


def _format_accuracy(value) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _format_latency(value) -> str:
    return "—" if value is None else f"{value / 1000:.2f}s"


def _render_benchmark_results(
    model_path: str,
    cloud_model: str,
    cloud_enabled: bool,
) -> None:
    if st.session_state.pop("_benchmark_reset_pending", False):
        for key in (
            "benchmark_local_count",
            "benchmark_cloud_calls",
            "benchmark_cost_cap",
            "benchmark_cpu_confirmed",
            "benchmark_cloud_confirmed",
        ):
            st.session_state.pop(key, None)
    st.markdown(
        '<div class="eyebrow">Controlled local versus cloud evaluation</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-title">Measure the cascade, not the marketing claim.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-copy">The same held-out questions go to the local 0.8B router and an '
        'OpenRouter baseline. The report compares strict task success, warm latency, paid API '
        'cost, and the local-first cascade.</div>',
        unsafe_allow_html=True,
    )
    all_cases = load_cases(BENCHMARK_PATH)
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False
    controls = st.columns(3)
    local_count = controls[0].slider(
        "Local questions",
        min_value=2,
        max_value=len(all_cases),
        value=len(all_cases) if has_gpu else 6,
        help="Questions are selected evenly across tool and cloud-fallback cases.",
        key="benchmark_local_count",
    )
    max_cloud_calls = min(10, local_count)
    if st.session_state.get("benchmark_cloud_calls", 2) > max_cloud_calls:
        st.session_state.benchmark_cloud_calls = max_cloud_calls
    cloud_calls = controls[1].number_input(
        "Paid cloud calls",
        min_value=0,
        max_value=max_cloud_calls,
        value=min(2, local_count),
        step=1,
        help="Hard maximum number of OpenRouter requests.",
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
    if has_gpu:
        cpu_confirmed = True
        st.success("CUDA is available. Latency will be measured on this GPU node.")
    else:
        st.warning(
            "CUDA is unavailable. A six-question CPU run takes roughly two minutes here; "
            "all 24 questions take about seven minutes."
        )
        cpu_confirmed = st.checkbox(
            "I understand this benchmark will run slowly on CPU.",
            value=False,
            key="benchmark_cpu_confirmed",
        )
    cloud_ready = bool(os.environ.get("OPENROUTER_API_KEY")) and cloud_enabled
    if cloud_calls:
        if not cloud_ready:
            st.error(
                "Paid comparison is not ready. Load OPENROUTER_API_KEY, restart Streamlit, "
                "and enable Allow cloud fallback—or set Paid cloud calls to 0."
            )
        cloud_confirmed = st.checkbox(
            "I approve up to "
            + str(cloud_calls)
            + " paid OpenRouter requests for this benchmark.",
            value=False,
            key="benchmark_cloud_confirmed",
        )
    else:
        cloud_confirmed = True
    can_run = (
        Path(model_path).expanduser().exists()
        and cpu_confirmed
        and cloud_confirmed
        and (cloud_calls == 0 or cloud_ready)
    )
    actions = st.columns([3, 1])
    run_clicked = actions[0].button(
        "Run benchmark now", type="primary", disabled=not can_run, width="stretch"
    )
    reset_clicked = actions[1].button(
        "Reset / start over",
        help="Hide the displayed report, clear the cached model, and reset controls.",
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
        try:
            cases = select_evenly(all_cases, int(local_count))
            local = _local_backend(model_path)
            status.write("Loading the local checkpoint…")
            load_started = time.perf_counter()
            local.load()
            load_seconds = round(time.perf_counter() - load_started, 2)
            status.write("Running one unmeasured warm-up question…")
            warmup_started = time.perf_counter()
            local.generate(cases[0]["query"], PERSONAL_TOOLS)
            warmup_seconds = round(time.perf_counter() - warmup_started, 2)
            local_bar = st.progress(0.0, text="Starting local questions…")

            def local_update(index, total, row):
                outcome = "correct" if row["success"] else "incorrect"
                local_bar.progress(
                    index / total,
                    text=f"Local {index}/{total}: {row['id']} · {outcome}",
                )

            local_results = run_local(cases, local, on_result=local_update)
            cloud_results = None
            stopped_reason = None
            if cloud_calls:
                cloud_cases = select_evenly(cases, int(cloud_calls))
                cloud_backend = OpenRouterToolBaseline(cloud_model, max_tokens=256)
                cloud_bar = st.progress(0.0, text="Starting capped cloud comparison…")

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
                cloud_model=cloud_model if cloud_calls else None,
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
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = write_report(
                report,
                REPO_ROOT / "results" / f"demo_benchmark_web_{timestamp}.json",
            )
            st.session_state.benchmark_report = str(output)
            st.session_state.benchmark_hide_saved = False
            status.update(
                label="Benchmark complete",
                state="complete",
                expanded=False,
            )
            st.success(f"Saved {output.relative_to(REPO_ROOT)}")
        except Exception as exc:
            status.update(label="Benchmark failed", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")

    result_dir = REPO_ROOT / "results"
    saved_candidates = sorted(
        result_dir.glob("demo_benchmark*.json"),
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
            "Paid calls require both the cloud toggle and explicit per-run confirmation. "
            "Set Paid cloud calls to 0 for a fully local run. Saved reports were not deleted."
        )
        if saved_candidates and st.button("Show latest saved report"):
            st.session_state.benchmark_hide_saved = False
            st.rerun()
        return
    report_path = candidates[0]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    comparison = report.get("comparison")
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
    if not comparison:
        local = report["local"]["summary"]
        cols = st.columns(3)
        cols[0].metric("Local task success", _format_accuracy(local.get("success_accuracy")))
        cols[1].metric("Local median latency", _format_latency(local.get("latency_p50_ms")))
        cols[2].metric("Local API cost", "$0")
        st.warning(
            "This report contains only the local run. Re-run with --cloud to produce the "
            "always-cloud and cascade comparison."
        )
        return
    rows = []
    for label, key in (
        ("Local only", "local_only"),
        ("Always cloud", "always_cloud"),
        ("Local-first cascade", "cascade"),
    ):
        summary = comparison[key]
        rows.append({
            "Strategy": label,
            "Questions": summary["n"],
            "Task success": _format_accuracy(summary.get("success_accuracy")),
            "Tool accuracy": _format_accuracy(summary.get("tool_accuracy")),
            "Median latency": _format_latency(summary.get("latency_p50_ms")),
            "P90 latency": _format_latency(summary.get("latency_p90_ms")),
            "API cost": "$" + f"{summary.get('total_api_cost_usd', 0):.6f}",
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    cols = st.columns(3)
    cols[0].metric("Cloud calls avoided", comparison["cloud_calls_avoided"])
    cols[1].metric("Cascade cloud calls", comparison["cascade_cloud_calls"])
    reduction = comparison.get("api_cost_reduction")
    cols[2].metric("Measured API-cost reduction", _format_accuracy(reduction))
    with st.expander("Per-question cascade decisions"):
        details = [
            {
                "ID": row["id"],
                "Expected": row["expected_route"],
                "Used": row["source"],
                "Correct": row["success"],
                "Latency": _format_latency(row.get("latency_ms")),
                "API cost": (
                    "unreported"
                    if row.get("cost_usd") is None
                    else "$" + f"{row['cost_usd']:.6f}"
                ),
            }
            for row in comparison["cascade_results"]
        ]
        st.dataframe(details, width="stretch", hide_index=True)
    st.caption(
        "Local API cost means no per-request vendor fee; hardware and electricity are not free. "
        "Latency is hardware-specific and should be reported with the GPU or CPU shown above."
    )


model_default = default_model_path(REPO_ROOT)
with st.sidebar:
    st.markdown("### Demo settings")
    mode = st.radio(
        "Experience",
        ["Personal assistant", "Benchmark results", "Research results"],
        help=(
            "Use the practical agent, inspect a capped local-versus-cloud benchmark, "
            "or explore project metrics."
        ),
    )
    assistant_mode = mode == "Personal assistant"
    benchmark_mode = mode == "Benchmark results"
    research_mode = mode == "Research results"
    active_tools = PERSONAL_TOOLS if assistant_mode else (DEMO_TOOLS if research_mode else [])
    history_key = "personal_history" if assistant_mode else "research_history"
    model_path = st.text_input("Merged checkpoint", value=str(model_default),
                               help="A merged Hugging Face checkpoint, normally v12-r16-e2/merged.")
    cloud_model = st.text_input("OpenRouter model", value=os.environ.get(
        "OPENROUTER_MODEL", "openai/gpt-4.1-mini"))
    cloud_enabled = st.toggle("Allow cloud fallback", value=bool(os.environ.get("OPENROUTER_API_KEY")))
    st.caption("The API key is read only from `OPENROUTER_API_KEY`; it is never shown or saved by the app.")
    if not benchmark_mode and st.button("Clear conversation", width="stretch"):
        st.session_state[history_key] = []
        st.rerun()
    if assistant_mode and st.button("Reset local tasks", width="stretch"):
        st.session_state.personal_workspace.reset()
        st.session_state[history_key] = []
        st.rerun()
    st.divider()
    if benchmark_mode:
        st.markdown("### Benchmark guardrails")
        st.caption(
            "Benchmark runs are launched explicitly from the page. Paid calls require separate "
            "confirmation and retain call, output-token, and reported-cost caps."
        )
    else:
        st.markdown("### Local allowlist")
        for tool in active_tools:
            st.markdown(
                f'<div class="tool-card"><code>{tool["name"]}</code><br>'
                f'<small>{tool["description"].split(".")[0]}.</small></div>',
                unsafe_allow_html=True,
            )

if benchmark_mode:
    _render_benchmark_results(model_path, cloud_model, cloud_enabled)
    st.stop()

checkpoint_ready = Path(model_path).expanduser().exists()
cloud_ready = bool(os.environ.get("OPENROUTER_API_KEY")) and cloud_enabled
if assistant_mode:
    eyebrow = "A practical local-first agent"
    title = "Your small local model knows when to use a tool."
    copy = (
        "Ask ordinary questions about a held-out calendar, tasks, expenses, and contacts. "
        "Qwen3.5-0.8B routes locally when a tool fits; general writing and reasoning fall back "
        "to a larger cloud model."
    )
else:
    eyebrow = "Research inspection mode"
    title = "A small local model decides what to call."
    copy = (
        "Inspect recorded experiment results and project files using the same local routing "
        "architecture. Questions outside that scope fall back to the cloud."
    )
st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-title">{title}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-copy">{copy}</div>', unsafe_allow_html=True)
status_html = (
    '<div class="status-row">'
    f'<span class="status-pill"><span class="dot {"good" if checkpoint_ready else "warn"}"></span>'
    f'<strong>Local checkpoint</strong> · {"ready" if checkpoint_ready else "not found"}</span>'
    f'<span class="status-pill"><span class="dot {"good" if cloud_ready else "warn"}"></span>'
    f'<strong>Cloud fallback</strong> · {"ready" if cloud_ready else "off"}</span>'
    '<span class="status-pill"><span class="dot good"></span><strong>Tools</strong> · validated allowlist</span>'
    + (
        '<span class="status-pill"><span class="dot good"></span><strong>Data</strong> · held out after training</span>'
        if assistant_mode else ""
    )
    + '</div>'
)
st.markdown(status_html, unsafe_allow_html=True)

st.markdown("#### Try a question")
if assistant_mode:
    examples = [
        ("Tomorrow", "What meetings do I have tomorrow?"),
        ("Spending", "How much did I spend on dining in November 2026?"),
        ("Add task", "Add prepare the live demo to my high-priority tasks, due Friday."),
        ("Use cloud", "Draft a polite two-sentence email asking to reschedule a meeting."),
    ]
    input_hint = "Ask about your schedule, tasks, spending, contacts, or a general question…"
else:
    examples = [
        ("xLAM score", "What BFCL score did xLAM-5K achieve?"),
        ("Compare runs", "Compare v1-r16-e2 and v12-r16-e2."),
        ("Find code", "Where does the project discuss xLAM decontamination?"),
        ("Use cloud", "Explain LoRA to a beginner in two sentences."),
    ]
    input_hint = "Ask about experiment results, project files, or a general question…"
example_cols = st.columns(len(examples))
selected_prompt = None
for column, (label, example) in zip(example_cols, examples):
    if column.button(label, width="stretch", help=example):
        selected_prompt = example

if history_key not in st.session_state:
    st.session_state[history_key] = []

for item in st.session_state[history_key]:
    with st.chat_message("user"):
        st.markdown(item["query"])
    with st.chat_message("assistant"):
        _render_trace(item["result"])

typed_prompt = st.chat_input(input_hint)
prompt = typed_prompt or selected_prompt
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            local = _local_backend(model_path)
            cloud = _cloud_backend(cloud_enabled, cloud_model)
            if assistant_mode:
                workspace = st.session_state.personal_workspace
                agent = DemoAgent(
                    REPO_ROOT,
                    local=local,
                    cloud=cloud,
                    tools=PERSONAL_TOOLS,
                    executor=workspace.execute,
                    formatter=format_personal_answer,
                )
            else:
                agent = DemoAgent(REPO_ROOT, local=local, cloud=cloud)
            with st.spinner("Routing locally…"):
                result = agent.ask(prompt).to_dict()
        except Exception as exc:
            result = {
                "route": "unavailable", "answer": f"Demo setup error: {type(exc).__name__}: {exc}",
                "local_latency_ms": 0.0, "cloud_latency_ms": None, "total_latency_ms": 0.0,
                "fallback_reason": None, "model_output": None, "calls": [], "tool_results": [],
            }
        _render_trace(result)
    st.session_state[history_key].append({"query": prompt, "result": result})

st.divider()
if assistant_mode:
    provenance = st.session_state.personal_workspace.provenance
    st.caption(
        "Held-out workspace · created after training · never used for SFT or BFCL · "
        "task additions remain in this browser session"
    )
    with st.expander("Why this data does not leak into training"):
        st.write(provenance.get("note", "This workspace was created after training."))
        st.write(
            "The model sees only the tool descriptions and your question at inference time. "
            "The calendar, ledger, tasks, and contacts are accessed only after a validated call."
        )
else:
    st.caption(
        "Research mode · local routing uses the same prompt, XML parser, and schema validation "
        "as the BFCL experiments."
    )
