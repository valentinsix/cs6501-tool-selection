from pathlib import Path

from toolsel.demo_benchmark import (
    comparison_summary,
    load_cases,
    run_cloud,
    run_local,
    score_prediction,
    select_evenly,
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
