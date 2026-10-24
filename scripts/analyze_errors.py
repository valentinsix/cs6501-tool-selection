#!/usr/bin/env python3
"""Join saved BFCL predictions to questions/gold answers and summarize errors.

This script does not run a model.  The broad ``official_error`` labels come from
``toolsel.eval_bfcl`` and BFCL's checker.  ``suggested_category`` is a documented
heuristic intended to speed up manual review, not replace it.

Example:
  python scripts/analyze_errors.py \
    --results results/bfcl_v12-r16-e2.json \
    --out-dir analysis/error_analysis/v12-r16-e2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toolsel.format import ParseError, parse_tool_calls


DEFAULT_COMPARISONS = [
    Path("results/bfcl_base-0.8b.json"),
    Path("results/bfcl_v1-r16-e2.json"),
    Path("results/bfcl_v12-r16-e2.json"),
    Path("results/bfcl_base-9b-fp8.json"),
]

DATE_TERMS = {
    "date", "time", "year", "month", "day", "hour", "minute", "timezone",
    "timestamp", "deadline", "start_time", "end_time", "check_in", "check_out",
}
LOCATION_TERMS = {
    "location", "city", "state", "country", "address", "origin", "destination",
    "airport", "region", "place", "latitude", "longitude", "coordinates", "zip",
}
NUMERIC_TERMS = {
    "amount", "price", "percent", "percentage", "rate", "quantity", "count", "number",
    "distance", "duration", "temperature", "weight", "height", "width", "length", "speed",
    "age", "year", "days", "hours", "minutes", "size", "limit", "minimum", "maximum",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def query_text(question: dict) -> str:
    return "\n".join(
        message["content"]
        for turn in question["question"]
        for message in turn
        if message["role"] == "user"
    )


def load_bfcl(bfcl_dir: Path, categories: list[str]) -> tuple[dict, dict]:
    questions: dict[str, dict] = {}
    gold: dict[str, list] = {}
    for category in categories:
        qpath = bfcl_dir / f"BFCL_v4_{category}.json"
        if not qpath.exists():
            raise FileNotFoundError(f"missing {qpath}; run ./scripts/get_bfcl.sh")
        for question in read_jsonl(qpath):
            questions[question["id"]] = question
        apath = bfcl_dir / "possible_answer" / f"BFCL_v4_{category}.json"
        if apath.exists():
            gold.update({row["id"]: row["ground_truth"] for row in read_jsonl(apath)})
    return questions, gold


def parse_prediction(prediction: dict, question: dict) -> list[dict]:
    try:
        return parse_tool_calls(prediction.get("output", ""), question["function"])
    except (ParseError, ValueError, SyntaxError):
        return []


def tool_map(question: dict) -> dict[str, dict]:
    return {tool["name"]: tool for tool in question["function"]}


def flatten_gold_calls(gold: list | None) -> list[dict]:
    calls = []
    for call in gold or []:
        if len(call) == 1:
            name, arguments = next(iter(call.items()))
            calls.append({"name": name, "arguments": arguments})
    return calls


def normalized_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def loose_equal(predicted: Any, gold: Any) -> bool:
    """Best-effort equality used only to locate likely mismatched parameters."""
    if isinstance(gold, dict) and isinstance(predicted, dict):
        return set(gold) == set(predicted) and all(
            loose_equal(predicted[key], value) for key, value in gold.items()
        )
    if isinstance(gold, list):
        # BFCL wraps acceptable values in a list.  For an array-valued argument,
        # one acceptable value is itself a list, so trying each alternative works.
        return any(loose_equal(predicted, candidate) for candidate in gold)
    if isinstance(predicted, str) and isinstance(gold, str):
        return predicted.strip().casefold() == gold.strip().casefold()
    return predicted == gold


def mismatched_arguments(pred_calls: list[dict], gold_calls: list[dict]) -> list[dict]:
    """Return likely value mismatches after aligning calls by function name."""
    remaining = list(pred_calls)
    mismatches = []
    for gold_call in gold_calls:
        index = next((i for i, call in enumerate(remaining)
                      if call["name"] == gold_call["name"]), None)
        if index is None:
            continue
        pred_call = remaining.pop(index)
        pred_args = pred_call.get("arguments", {})
        gold_args = gold_call.get("arguments", {})
        for key in sorted(set(pred_args) | set(gold_args)):
            if key not in pred_args or key not in gold_args:
                continue
            if not loose_equal(pred_args[key], gold_args[key]):
                mismatches.append({
                    "tool": gold_call["name"],
                    "argument": key,
                    "predicted": pred_args[key],
                    "accepted": gold_args[key],
                })
    return mismatches


def parameter_spec(question: dict, tool_name: str, argument: str) -> dict:
    tool = tool_map(question).get(tool_name, {})
    return tool.get("parameters", {}).get("properties", {}).get(argument, {})


def contains_term(text: str, terms: set[str]) -> bool:
    lowered = text.casefold().replace("-", "_")
    return any(term in lowered for term in terms)


def suggest_value_category(question: dict, query: str, mismatches: list[dict]) -> tuple[str, str]:
    """Suggest a fine-grained category and confidence for wrong-value errors."""
    if not mismatches:
        return "value_mismatch_unresolved", "low"

    enriched = []
    for mismatch in mismatches:
        spec = parameter_spec(question, mismatch["tool"], mismatch["argument"])
        descriptor = f'{mismatch["argument"]} {spec.get("description", "")}'
        enriched.append((mismatch, spec, descriptor))

    if any(contains_term(desc, DATE_TERMS) for _, _, desc in enriched):
        return "date_time", "high"
    if any(contains_term(desc, LOCATION_TERMS) for _, _, desc in enriched):
        return "location", "high"
    if any(spec.get("enum") for _, spec, _ in enriched):
        return "enum_alias", "high"
    if any(spec.get("type") in {"array", "tuple", "dict", "object"}
           or isinstance(m["predicted"], (list, dict)) for m, spec, _ in enriched):
        return "list_structure", "medium"
    if any(spec.get("type") == "boolean" for _, spec, _ in enriched):
        return "default_or_boolean", "medium"
    if any(contains_term(desc, NUMERIC_TERMS)
           or isinstance(m["predicted"], (int, float)) for m, _, desc in enriched):
        return "numeric_unit", "medium"
    if any("default" in spec for _, spec, _ in enriched):
        return "default_inference", "medium"

    for mismatch, _, _ in enriched:
        predicted = mismatch["predicted"]
        accepted = mismatch["accepted"]
        if isinstance(predicted, str):
            candidates = accepted if isinstance(accepted, list) else [accepted]
            if any(isinstance(candidate, str)
                   and normalized_text(predicted) == normalized_text(candidate)
                   for candidate in candidates):
                return "string_formatting", "high"
            if predicted.casefold() in query.casefold():
                return "literal_copy_or_normalization", "medium"
    return "schema_semantics", "low"


def suggested_category(prediction: dict, question: dict, gold: list | None) -> tuple[str, str, list[dict]]:
    official = prediction.get("error")
    structural = {
        "wrong_tool": "tool_selection",
        "hallucinated_tool": "hallucinated_tool",
        "missing_args": "missing_argument",
        "extra_args": "extra_argument",
        "wrong_type": "wrong_type",
        "multiple_calls": "call_count",
        "wrong_call_count": "call_count",
        "no_call": "no_call",
        "malformed": "malformed_output",
        "called_tool": "should_abstain",
    }
    if official in structural:
        return structural[official], "high", []
    if official != "wrong_values":
        return official or "unknown", "high", []
    pred_calls = parse_prediction(prediction, question)
    gold_calls = flatten_gold_calls(gold)
    mismatches = mismatched_arguments(pred_calls, gold_calls)
    category, confidence = suggest_value_category(question, query_text(question), mismatches)
    return category, confidence, mismatches


def comparison_name(path: Path) -> str:
    name = path.stem
    return name.removeprefix("bfcl_")


def load_comparisons(paths: list[Path]) -> dict[str, dict[str, dict]]:
    comparisons = {}
    for path in paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        comparisons[comparison_name(path)] = {p["id"]: p for p in data["predictions"]}
    return comparisons


def status(prediction: dict | None) -> str:
    if prediction is None:
        return "missing"
    return "correct" if prediction.get("valid") else prediction.get("error", "incorrect")


def make_rows(result: dict, questions: dict, gold: dict, comparisons: dict) -> list[dict]:
    rows = []
    for prediction in result["predictions"]:
        if prediction.get("valid"):
            continue
        example_id = prediction["id"]
        question = questions[example_id]
        gold_answer = gold.get(example_id)
        pred_calls = parse_prediction(prediction, question)
        category, confidence, mismatches = suggested_category(
            prediction, question, gold_answer)
        row = {
            "id": example_id,
            "bfcl_category": prediction["category"],
            "official_error": prediction.get("error"),
            "suggested_category": category,
            "confidence": confidence,
            "query": query_text(question),
            "tool_names": compact([tool["name"] for tool in question["function"]]),
            "gold": compact(gold_answer),
            "prediction": compact(pred_calls) if pred_calls else prediction.get("output", "").strip(),
            "mismatches": compact(mismatches),
            "checker_detail": prediction.get("checker_detail", ""),
            "reviewer_category": "",
            "reviewer_notes": "",
        }
        for name, by_id in comparisons.items():
            row[f"status_{name}"] = status(by_id.get(example_id))
        rows.append(row)
    return rows


def stratified_review(rows: list[dict], size: int) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["suggested_category"]].append(row)
    chosen = []
    # One example from every category first, largest groups first.
    for category in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        if len(chosen) >= size:
            break
        chosen.append(groups[category][0])
    # Fill remaining slots round-robin from the most common categories.
    offset = 1
    while len(chosen) < size:
        added = False
        for category in sorted(groups, key=lambda key: (-len(groups[key]), key)):
            if offset < len(groups[category]):
                chosen.append(groups[category][offset])
                added = True
                if len(chosen) >= size:
                    break
        if not added:
            break
        offset += 1
    return chosen


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_examples(path: Path, rows: list[dict]) -> None:
    lines = [
        "# Manual review sample",
        "",
        "Fine-grained categories below are heuristic suggestions. Confirm or replace them in ",
        "`review_sample.csv` using the `reviewer_category` and `reviewer_notes` columns.",
        "",
    ]
    for i, row in enumerate(rows, 1):
        lines.extend([
            f'## {i}. `{row["id"]}`',
            "",
            f'- Official error: `{row["official_error"]}`',
            f'- Suggested category: `{row["suggested_category"]}` ({row["confidence"]} confidence)',
            f'- Candidate tools: `{row["tool_names"]}`',
            "",
            f'**Request:** {row["query"]}',
            "",
            f'**Gold:** `{row["gold"]}`',
            "",
            f'**Prediction:** `{row["prediction"]}`',
            "",
            f'**Detected mismatch:** `{row["mismatches"]}`',
            "",
        ])
    path.write_text("\n".join(lines))


def write_summary(path: Path, source: Path, result: dict, rows: list[dict], comparisons: dict) -> None:
    official = Counter(row["official_error"] for row in rows)
    suggested = Counter(row["suggested_category"] for row in rows)
    category_counts = Counter(row["bfcl_category"] for row in rows)
    lines = [
        "# BFCL error-analysis summary",
        "",
        f"Source: `{source}`",
        "",
        "## Evaluation accuracy",
        "",
        "| Category | N | Accuracy | Tool selection | Args given tool |",
        "|---|---:|---:|---:|---:|",
    ]
    for category, values in result["categories"].items():
        lines.append(
            f'| {category} | {values["n"]} | {100 * values["accuracy"]:.1f}% | '
            f'{100 * values["tool"]:.1f}% | {100 * values["args_given_tool"]:.1f}% |'
        )
    lines.extend([
        "",
        "## Official errors",
        "",
        "| Error | Count |",
        "|---|---:|",
    ])
    lines.extend(f"| {name} | {count} |" for name, count in official.most_common())
    lines.extend([
        "",
        "## Suggested root causes",
        "",
        "These are heuristic suggestions and require confirmation from the review sample.",
        "",
        "| Suggested category | Count |",
        "|---|---:|",
    ])
    lines.extend(f"| {name} | {count} |" for name, count in suggested.most_common())
    lines.extend([
        "",
        "## Scope",
        "",
        f'- Total errors: {len(rows)}',
        "- Errors by BFCL category: " + ", ".join(
            f"{name}={count}" for name, count in category_counts.items()),
        "- Comparison models: " + ", ".join(f"`{name}`" for name in comparisons),
        "",
        "Review `review_examples.md`, then fill `reviewer_category` in `review_sample.csv`.",
        "Do not treat suggested-category counts as final until the sample has been checked.",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/bfcl_v12-r16-e2.json"))
    parser.add_argument("--bfcl-dir", type=Path, default=Path("data/bfcl"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("analysis/error_analysis/v12-r16-e2"))
    parser.add_argument("--review-size", type=int, default=12)
    parser.add_argument("--compare", type=Path, nargs="*", default=DEFAULT_COMPARISONS)
    args = parser.parse_args()

    result = json.loads(args.results.read_text())
    categories = list(result["categories"])
    questions, gold = load_bfcl(args.bfcl_dir, categories)
    comparisons = load_comparisons(args.compare)
    rows = make_rows(result, questions, gold, comparisons)
    review = stratified_review(rows, args.review_size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "all_errors.csv", rows)
    write_csv(args.out_dir / "review_sample.csv", review)
    write_examples(args.out_dir / "review_examples.md", review)
    write_summary(args.out_dir / "summary.md", args.results, result, rows, comparisons)
    print(f"{len(rows)} errors -> {args.out_dir / 'all_errors.csv'}")
    print(f"{len(review)} review examples -> {args.out_dir / 'review_examples.md'}")
    print(f"summary -> {args.out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
