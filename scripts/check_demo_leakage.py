#!/usr/bin/env python3
"""Check exact demo identifiers against V1/V2 training data and BFCL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolsel.personal_tools import PERSONAL_TOOLS


def markers(workspace: dict) -> dict[str, str]:
    values = {tool["name"]: "tool_name" for tool in PERSONAL_TOOLS}
    for contact in workspace.get("contacts", []):
        values[contact["email"]] = "contact_email"
        values[contact["phone"]] = "contact_phone"
    for event in workspace.get("calendar", []):
        values[event["title"]] = "calendar_title"
    for task in workspace.get("tasks", []):
        values[task["title"]] = "task_title"
    return values


def candidate_files(repo: Path) -> list[Path]:
    files = []
    for version in ("v1", "v2"):
        for name in ("train.jsonl", "val.jsonl"):
            path = repo / "data" / "gen" / version / name
            if path.is_file():
                files.append(path)
    files.extend(sorted((repo / "data" / "bfcl").glob("BFCL_v4_*.json")))
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="demo/data/personal_workspace.json")
    parser.add_argument("--out")
    args = parser.parse_args()
    repo = REPO_ROOT
    workspace_path = repo / args.workspace
    workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
    checks = markers(workspace)
    eval_path = repo / "demo" / "data" / "personal_eval.jsonl"
    if eval_path.is_file():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                checks[json.loads(line)["query"]] = "benchmark_query"
    files = candidate_files(repo)
    if not files:
        raise SystemExit("No V1/V2 or BFCL files found; download them before running this check.")
    contents = {path: path.read_text(encoding="utf-8", errors="replace").lower() for path in files}
    overlaps = []
    for marker, kind in checks.items():
        for path, text in contents.items():
            if marker.lower() in text:
                overlaps.append({
                    "kind": kind,
                    "marker": marker,
                    "file": path.relative_to(repo).as_posix(),
                })
    report = {
        "workspace": args.workspace,
        "method": "case-insensitive exact-string scan",
        "scope": "V1/V2 train+val and BFCL v4 question files",
        "files_scanned": len(files),
        "bytes_scanned": sum(path.stat().st_size for path in files),
        "markers_checked": len(checks),
        "overlaps": overlaps,
        "passed": not overlaps,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out:
        (repo / args.out).write_text(rendered + "\n", encoding="utf-8")
    if overlaps:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
