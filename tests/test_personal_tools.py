import json
from datetime import date
from pathlib import Path

from toolsel.demo_agent import DemoAgent
from toolsel.personal_tools import PERSONAL_TOOLS, PersonalWorkspace, format_personal_answer


DATA = Path(__file__).parents[1] / "demo" / "data" / "personal_workspace.json"


class FakeLocal:
    def __init__(self, output):
        self.output = output

    def generate(self, query, tools):
        assert tools == PERSONAL_TOOLS
        return self.output


class ForbiddenCloud:
    def respond(self, query):
        raise AssertionError("local workspace calls must not use the cloud")


def test_workspace_provenance_is_explicitly_held_out():
    data = json.loads(DATA.read_text())
    assert data["provenance"]["training_use"] == "none"
    assert data["provenance"]["bfcl_use"] == "none"


def test_calendar_resolves_tomorrow_deterministically():
    workspace = PersonalWorkspace.from_file(DATA, today=date(2026, 11, 30))
    result = workspace.execute({
        "name": "local_calendar_events",
        "arguments": {"date": "tomorrow"},
    })
    assert result["date"] == "2026-12-01"
    assert [event["title"] for event in result["events"]] == [
        "Advisor check-in", "Agent demo review"
    ]


def test_expense_summary_filters_month_and_category():
    workspace = PersonalWorkspace.from_file(DATA)
    result = workspace.execute({
        "name": "local_expense_summary",
        "arguments": {"month": "2026-11", "category": "dining"},
    })
    assert result["transaction_count"] == 3
    assert result["total_usd"] == 49.95


def test_added_task_is_session_only_and_resettable():
    workspace = PersonalWorkspace.from_file(DATA)
    result = workspace.execute({
        "name": "local_task_add",
        "arguments": {"title": "Prepare live demo", "due_date": "Friday", "priority": "high"},
    })
    assert result["added"]["session_only"] is True
    assert len(workspace.tasks) == 5
    workspace.reset()
    assert len(workspace.tasks) == 4


def test_agent_routes_unseen_personal_schema_locally(tmp_path):
    workspace = PersonalWorkspace.from_file(DATA, today=date(2026, 11, 30))
    output = (
        "<tool_call>\n<function=local_calendar_events>\n<parameter=date>\n"
        "tomorrow\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    agent = DemoAgent(
        tmp_path,
        local=FakeLocal(output),
        cloud=ForbiddenCloud(),
        tools=PERSONAL_TOOLS,
        executor=workspace.execute,
        formatter=format_personal_answer,
    )
    result = agent.ask("What meetings do I have tomorrow?")
    assert result.route == "local"
    assert "Advisor check-in" in result.answer
    assert result.calls[0]["name"] == "local_calendar_events"
