"""Held-out personal-assistant tools for the practical local-agent demo.

These schemas and records were created after model training. The workspace is
small and local; task additions live only in the current Streamlit session.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from toolsel.schema import validate_call, validate_tool


PERSONAL_TOOLS: list[dict[str, Any]] = [
    {
        "name": "local_calendar_events",
        "description": (
            "Look up the user's local calendar events for a date. Use this for schedule, meeting, "
            "appointment, availability, today, tomorrow, or weekday questions."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Date as today, tomorrow, a weekday name, or YYYY-MM-DD.",
                }
            },
            "required": ["date"],
        },
    },
    {
        "name": "local_task_list",
        "description": "List the user's local tasks, optionally filtered by open or completed status.",
        "parameters": {
            "type": "dict",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Which tasks to show.",
                    "enum": ["open", "done", "all"],
                }
            },
            "required": [],
        },
    },
    {
        "name": "local_task_add",
        "description": (
            "Add a task to the user's local session. Use when the user asks to add, remember, "
            "create, or put something on their task list."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "title": {"type": "string", "description": "Short description of the task."},
                "due_date": {
                    "type": "string",
                    "description": "Optional due date such as Friday, tomorrow, or YYYY-MM-DD.",
                },
                "priority": {
                    "type": "string",
                    "description": "Task priority.",
                    "enum": ["low", "medium", "high"],
                },
            },
            "required": ["title"],
        },
    },
    {
        "name": "local_expense_summary",
        "description": (
            "Summarize the user's local expense ledger for a month and optional category. "
            "Use for spending, purchases, costs, totals, or transaction questions."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "month": {"type": "string", "description": "Month in YYYY-MM format."},
                "category": {
                    "type": "string",
                    "description": "Optional category such as dining, groceries, transport, or software.",
                },
            },
            "required": ["month"],
        },
    },
    {
        "name": "local_contact_lookup",
        "description": (
            "Find a person in the user's local contacts. Use for email address, phone number, "
            "role, or contact-detail questions."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "name": {"type": "string", "description": "Full or partial contact name."}
            },
            "required": ["name"],
        },
    },
]

for _tool in PERSONAL_TOOLS:
    validate_tool(_tool)


WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class PersonalWorkspace:
    """In-memory view of the held-out JSON workspace, including session-only task changes."""

    def __init__(self, data: dict[str, Any], today: date | None = None):
        self.data = copy.deepcopy(data)
        self.today = today or date.today()
        self.tasks = copy.deepcopy(data.get("tasks", []))

    @classmethod
    def from_file(cls, path: str | Path, today: date | None = None) -> "PersonalWorkspace":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.load(handle), today=today)

    @property
    def provenance(self) -> dict[str, Any]:
        return self.data.get("provenance", {})

    def reset(self) -> None:
        self.tasks = copy.deepcopy(self.data.get("tasks", []))

    def _resolve_date(self, value: str) -> date:
        raw = value.strip().lower()
        if raw == "today":
            return self.today
        if raw == "tomorrow":
            return self.today + timedelta(days=1)
        if raw in WEEKDAYS:
            offset = (WEEKDAYS.index(raw) - self.today.weekday()) % 7
            return self.today + timedelta(days=offset)
        try:
            return date.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError("date must be today, tomorrow, a weekday, or YYYY-MM-DD") from exc

    def _calendar(self, requested: str) -> dict[str, Any]:
        target = self._resolve_date(requested)
        weekday = WEEKDAYS[target.weekday()]
        events = [
            event for event in self.data.get("calendar", [])
            if event.get("weekday", "").lower() == weekday or event.get("date") == target.isoformat()
        ]
        events.sort(key=lambda event: event.get("start", ""))
        return {"date": target.isoformat(), "weekday": weekday.title(), "events": events}

    def _list_tasks(self, status: str = "open") -> dict[str, Any]:
        status = status or "open"
        tasks = self.tasks if status == "all" else [
            task for task in self.tasks if task.get("status") == status
        ]
        return {"status": status, "tasks": tasks}

    def _add_task(self, title: str, due_date: str | None = None,
                  priority: str = "medium") -> dict[str, Any]:
        title = title.strip()
        if not title:
            raise ValueError("task title cannot be empty")
        existing = [
            int(match.group(1)) for task in self.tasks
            if (match := re.fullmatch(r"T-(\d+)", str(task.get("id", ""))))
        ]
        task = {
            "id": f"T-{max(existing, default=100) + 1}",
            "title": title,
            "due_date": due_date or "unscheduled",
            "priority": priority or "medium",
            "status": "open",
            "session_only": True,
        }
        self.tasks.append(task)
        return {
            "added": task,
            "open_task_count": sum(item.get("status") == "open" for item in self.tasks),
        }

    def _expenses(self, month: str, category: str | None = None) -> dict[str, Any]:
        if not re.fullmatch(r"\d{4}-\d{2}", month):
            raise ValueError("month must use YYYY-MM format")
        category_normalized = category.strip().lower() if category else None
        transactions = [
            row for row in self.data.get("expenses", []) if row.get("date", "").startswith(month)
        ]
        if category_normalized:
            transactions = [
                row for row in transactions
                if row.get("category", "").lower() == category_normalized
            ]
        return {
            "month": month,
            "category": category_normalized or "all",
            "total_usd": round(sum(float(row["amount_usd"]) for row in transactions), 2),
            "transaction_count": len(transactions),
            "transactions": transactions,
        }

    def _contact(self, name: str) -> dict[str, Any]:
        query = name.strip().lower()
        if not query:
            raise ValueError("contact name cannot be empty")
        contacts = [
            contact for contact in self.data.get("contacts", [])
            if query in contact.get("name", "").lower()
        ]
        return {"query": name, "contacts": contacts}

    def execute(self, call: dict[str, Any]) -> dict[str, Any]:
        validate_call(call, PERSONAL_TOOLS)
        name, args = call["name"], call["arguments"]
        if name == "local_calendar_events":
            return self._calendar(args["date"])
        if name == "local_task_list":
            return self._list_tasks(args.get("status", "open"))
        if name == "local_task_add":
            return self._add_task(
                args["title"], args.get("due_date"), args.get("priority", "medium")
            )
        if name == "local_expense_summary":
            return self._expenses(args["month"], args.get("category"))
        if name == "local_contact_lookup":
            return self._contact(args["name"])
        raise ValueError(f"Tool {name!r} is not allowlisted")


def format_personal_answer(call: dict[str, Any], result: dict[str, Any]) -> str:
    """Render local workspace results without asking a second model."""
    name = call["name"]
    if name == "local_calendar_events":
        heading = f"**{result['weekday']}, {result['date']}**"
        if not result["events"]:
            return heading + "\n\nNo events are scheduled."
        rows = [heading]
        for event in result["events"]:
            rows.append(
                f"- **{event['start']}–{event['end']}** — "
                f"{event['title']} · {event['location']}"
            )
        return "\n".join(rows)
    if name == "local_task_list":
        tasks = result["tasks"]
        if not tasks:
            return f"No **{result['status']}** tasks found."
        rows = [f"**{result['status'].title()} tasks**"]
        rows.extend(
            f"- {task['id']} · {task['title']} — {task['priority']} priority, "
            f"due {task['due_date']}"
            for task in tasks
        )
        return "\n".join(rows)
    if name == "local_task_add":
        task = result["added"]
        return (
            f"Added **{task['title']}** to the local task list ({task['id']}).\n\n"
            f"Priority: {task['priority']} · Due: {task['due_date']} · Session only"
        )
    if name == "local_expense_summary":
        label = result["category"] if result["category"] != "all" else "all categories"
        rows = [
            f"You spent **$" + f"{result['total_usd']:.2f}** on {label} in "
            f"**{result['month']}** across {result['transaction_count']} transactions."
        ]
        rows.extend(
            f"- {item['date']} · {item['merchant']} · $" + f"{item['amount_usd']:.2f}"
            for item in result["transactions"]
        )
        return "\n".join(rows)
    if name == "local_contact_lookup":
        if not result["contacts"]:
            return f"No local contact matched **{result['query']}**."
        rows = []
        for contact in result["contacts"]:
            rows.append(
                f"**{contact['name']}** — {contact['role']}\n\n"
                f"- Email: {contact['email']}\n- Phone: {contact['phone']}"
            )
        return "\n\n".join(rows)
    return json.dumps(result, indent=2)
