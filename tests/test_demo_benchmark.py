import json
from pathlib import Path

from toolsel.demo_benchmark import (
    benchmark_live_model,
    comparison_summary,
    load_recorded_baselines,
    load_cases,
    run_cloud,
    run_local,
    score_prediction,
    select_evenly,
    summarize_live_model,
)


DATA = Path(__file__).parents[1] / "demo" / "data" / "personal_eval.jsonl"


class FakeLocal:
    def generate(self, query, tools):
        if "meetings" in query:
            return (
                "<tool_call><function=local_calendar_events>"
                "<parameter=date>tomorrow</parameter>"
                "</function></tool_call><|im_end|>"
            )
        return "This needs general reasoning.<|im_end|>"


class FakeCloud:
    def predict(self, query, tools):
        if "meetings" in query:
            calls = [{"name": "local_calendar_events", "arguments": {"date": "tomorrow"}}]
            cost = 0.001
        else:
            calls = []
            cost = 0.002
        return {"calls": calls, "output": "cloud", "cost_usd": cost}


def _cases():
    return [
        {
            "id": "tool",
            "query": "What meetings do I have tomorrow?",
            "expected_route": "tool",
            "expected_tool": "local_calendar_events",
            "expected_arguments": {"date": "tomorrow"},
        },
        {
            "id": "cloud",
            "query": "Draft a kind email.",
            "expected_route": "cloud",
        },
    ]


def test_held_out_benchmark_has_balanced_routes():
    rows = load_cases(DATA)
    assert len(rows) == 24
    assert sum(row["expected_route"] == "tool" for row in rows) == 18
    assert sum(row["expected_route"] == "cloud" for row in rows) == 6
    selected = select_evenly(rows, 10)
    assert len(selected) == 10
    assert {row["expected_route"] for row in selected} == {"tool", "cloud"}


def test_argument_scoring_accepts_minor_natural_variation():
    case = {
        "expected_route": "tool",
        "expected_tool": "local_contact_lookup",
        "expected_arguments": {"name": "Dr. Maya Rivera"},
    }
    prediction = {
        "calls": [{"name": "local_contact_lookup", "arguments": {"name": "Maya Rivera"}}]
    }
    assert score_prediction(case, prediction)["success"] is True


def test_local_cloud_and_cascade_comparison():
    cases = _cases()
    local_updates = []
    cloud_updates = []
    local = run_local(
        cases,
        FakeLocal(),
        on_result=lambda index, total, row: local_updates.append((index, total, row["id"])),
    )
    cloud, reason = run_cloud(
        cases,
        FakeCloud(),
        max_calls=2,
        max_cost_usd=0.01,
        on_result=lambda index, total, row: cloud_updates.append((index, total, row["id"])),
    )
    assert reason is None
    assert local_updates == [(1, 2, "tool"), (2, 2, "cloud")]
    assert cloud_updates == [(1, 2, "tool"), (2, 2, "cloud")]
    comparison = comparison_summary(local, cloud)
    assert comparison["local_only"]["success_accuracy"] == 1.0
    assert comparison["always_cloud"]["success_accuracy"] == 1.0
    assert comparison["cascade"]["success_accuracy"] == 1.0
    assert comparison["cascade_cloud_calls"] == 1
    assert comparison["cloud_calls_avoided"] == 1
    assert comparison["always_cloud"]["total_api_cost_usd"] == 0.003
    assert comparison["cascade"]["total_api_cost_usd"] == 0.002


def test_reported_cost_cap_stops_subsequent_calls():
    results, reason = run_cloud(
        _cases(), FakeCloud(), max_calls=10, max_cost_usd=0.0005
    )
    assert len(results) == 1
    assert "cost cap" in reason


def test_live_model_summary_reports_sequential_throughput():
    results = [
        {
            "expected_route": "cloud",
            "success": True,
            "route_correct": True,
            "tool_correct": None,
            "arguments_correct": None,
            "latency_ms": 250.0,
            "cost_usd": 0.0,
        },
        {
            "expected_route": "cloud",
            "success": True,
            "route_correct": True,
            "tool_correct": None,
            "arguments_correct": None,
            "latency_ms": 750.0,
            "cost_usd": 0.0,
        },
    ]
    summary = summarize_live_model(results)
    assert summary["inference_seconds"] == 1.0
    assert summary["sequential_requests_per_s"] == 2.0


def test_live_model_benchmark_loads_runs_and_unloads(monkeypatch):
    import torch
    import toolsel.demo_benchmark as benchmark_module

    class Parameter:
        def numel(self):
            return 800_000_000

    class Model:
        def parameters(self):
            return [Parameter()]

    class Backend(FakeLocal):
        last = None

        def __init__(self, model_path, max_new_tokens, allow_remote):
            super().__init__()
            self.model_path = model_path
            self.max_new_tokens = max_new_tokens
            self.allow_remote = allow_remote
            self.model = Model()
            self.device = torch.device("cpu")
            self.unloaded = False
            Backend.last = self

        def load(self):
            return None

        def unload(self):
            self.unloaded = True

    monkeypatch.setattr(benchmark_module, "LocalToolModel", Backend)
    result = benchmark_live_model(
        model_id="fake-2b",
        label="Fake 2B",
        model_path="example/fake-2b",
        cases=_cases(),
    )
    assert result["summary"]["n"] == 2
    assert result["summary"]["success_accuracy"] == 1.0
    assert result["params_b"] == 0.8
    assert result["peak_gb"] is None
    assert Backend.last.allow_remote is True
    assert Backend.last.unloaded is True


def test_recorded_baselines_load_local_and_selected_larger_models(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    for suffix, accuracy in (("v12-r16-e2", 0.81), ("base-2b", 0.80)):
        payload = {
            "mean_accuracy": accuracy,
            "categories": {"one": {"n": 2}, "two": {"n": 3}},
        }
        write(f"bfcl_{suffix}.json", payload)
        write(f"bfclx_{suffix}.json", payload)
    for suffix in ("v1-r16-e3", "base-2b"):
        write(
            f"eff_vllm_{suffix}.json",
            {
                "latency_p50_s": 0.25,
                "latency_p90_s": 0.5,
                "requests_per_s": 30.0,
                "gpu": "test GPU",
                "quantization": None,
            },
        )
        write(
            f"eff_hf_{suffix}.json",
            {"peak_gb": 2.5, "quantization": None},
        )

    rows = load_recorded_baselines(tmp_path, ["base-2b"])
    assert [row["id"] for row in rows] == ["toolsel-v12", "base-2b"]
    assert rows[0]["main_accuracy"] == 0.81
    assert rows[1]["main_n"] == 5


def test_recorded_baselines_reject_unknown_models(tmp_path):
    try:
        load_recorded_baselines(tmp_path, ["unknown"])
    except ValueError as exc:
        assert "unknown recorded baseline" in str(exc)
    else:
        raise AssertionError("unknown baseline should fail before reading files")
