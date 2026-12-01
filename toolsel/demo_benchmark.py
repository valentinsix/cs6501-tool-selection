"""Controlled benchmark utilities for the ToolSel website.

The local 0.8B model and an optional OpenRouter model see the same held-out
questions and tool schemas. Results include strict routing/task accuracy,
warm latency, reported API cost, and a simulated local-first cascade.

The website also displays recorded Qwen3.5 2B/4B/9B baselines. Those use the
project's BFCL results and same-hardware efficiency measurements; they are not
mixed into the smaller held-out application benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from toolsel.data.api_teacher import to_openai_tools
from toolsel.demo_agent import LocalToolModel, first_assistant_turn
from toolsel.format import ParseError, parse_tool_calls
from toolsel.personal_tools import PERSONAL_TOOLS
from toolsel.schema import SchemaError, validate_call


RECORDED_BASELINES = {
    "base-2b": {
        "label": "Qwen3.5-2B base",
        "role": "Larger untuned",
        "model_path": "Qwen/Qwen3.5-2B",
        "result_suffix": "base-2b",
        "efficiency_suffix": "base-2b",
    },
    "base-4b": {
        "label": "Qwen3.5-4B base",
        "role": "Larger untuned",
        "model_path": "Qwen/Qwen3.5-4B",
        "result_suffix": "base-4b",
        "efficiency_suffix": "base-4b",
    },
    "base-9b-fp8": {
        "label": "Qwen3.5-9B base",
        "role": "Larger untuned",
        "model_path": "Qwen/Qwen3.5-9B",
        "result_suffix": "base-9b-fp8",
        "efficiency_suffix": "base-9b-fp8",
    },
}

_RECORDED_LOCAL = {
    "label": "ToolSel 0.8B · v12",
    "role": "Fine-tuned local",
    "result_suffix": "v12-r16-e2",
    # v12 has the same merged 0.8B architecture as v1; v1 is the recorded
    # efficiency run used by the project's existing plots and write-up.
    "efficiency_suffix": "v1-r16-e3",
}


def load_recorded_baselines(
    results_dir: str | Path,
    baseline_ids: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    """Load the apples-to-apples BFCL and efficiency comparison shown on the website."""
    unknown = sorted(set(baseline_ids) - RECORDED_BASELINES.keys())
    if unknown:
        raise ValueError(f"unknown recorded baseline(s): {', '.join(unknown)}")
    root = Path(results_dir)
    specs = [("toolsel-v12", _RECORDED_LOCAL)] + [
        (baseline_id, RECORDED_BASELINES[baseline_id]) for baseline_id in baseline_ids
    ]
    rows = []
    for model_id, spec in specs:
        result_suffix = spec["result_suffix"]
        efficiency_suffix = spec["efficiency_suffix"]
        main = json.loads((root / f"bfcl_{result_suffix}.json").read_text(encoding="utf-8"))
        transfer = json.loads(
            (root / f"bfclx_{result_suffix}.json").read_text(encoding="utf-8")
        )
        latency = json.loads(
            (root / f"eff_vllm_{efficiency_suffix}.json").read_text(encoding="utf-8")
        )
        memory = json.loads(
            (root / f"eff_hf_{efficiency_suffix}.json").read_text(encoding="utf-8")
        )
        rows.append({
            "id": model_id,
            "label": spec["label"],
            "role": spec["role"],
            "main_accuracy": main["mean_accuracy"],
            "main_n": sum(category["n"] for category in main["categories"].values()),
            "transfer_accuracy": transfer["mean_accuracy"],
            "transfer_n": sum(
                category["n"] for category in transfer["categories"].values()
            ),
            "latency_p50_s": latency["latency_p50_s"],
            "latency_p90_s": latency["latency_p90_s"],
            "requests_per_s": latency["requests_per_s"],
            "peak_gb": memory["peak_gb"],
            "gpu": latency["gpu"],
            "latency_quantization": latency.get("quantization"),
            "memory_quantization": memory.get("quantization"),
        })
    return rows


def summarize_live_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Add sequential throughput to the normal application-benchmark summary."""
    summary = summarize(results)
    inference_seconds = sum(
        float(row["latency_ms"]) for row in results if row.get("latency_ms") is not None
    ) / 1000
    summary["inference_seconds"] = round(inference_seconds, 2)
    summary["sequential_requests_per_s"] = (
        round(len(results) / inference_seconds, 2) if inference_seconds else None
    )
    return summary


def benchmark_live_model(
    *,
    model_id: str,
    label: str,
    model_path: str,
    cases: list[dict[str, Any]],
    max_new_tokens: int = 192,
    allow_remote: bool = True,
    on_result: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Load, warm, evaluate, measure, and unload one model.

    This intentionally uses the same Hugging Face backend, prompts, decoding,
    questions, and GPU for every live model. Call it serially to avoid keeping
    multiple checkpoints resident at once.
    """
    import torch

    backend = LocalToolModel(
        model_path,
        max_new_tokens=max_new_tokens,
        allow_remote=allow_remote,
    )
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        load_started = time.perf_counter()
        backend.load()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        load_seconds = round(time.perf_counter() - load_started, 2)
        params_b = round(
            sum(parameter.numel() for parameter in backend.model.parameters()) / 1e9,
            3,
        )
        weights_gb = (
            round(torch.cuda.memory_allocated() / 2**30, 2)
            if backend.device.type == "cuda"
            else None
        )

        warmup_started = time.perf_counter()
        backend.generate(cases[0]["query"], PERSONAL_TOOLS)
        if backend.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        warmup_seconds = round(time.perf_counter() - warmup_started, 2)

        results = run_local(cases, backend, on_result=on_result)
        if backend.device.type == "cuda":
            torch.cuda.synchronize()
        peak_gb = (
            round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if backend.device.type == "cuda"
            else None
        )
        hardware = (
            torch.cuda.get_device_name(0)
            if backend.device.type == "cuda"
            else str(backend.device).upper()
        )
        return {
            "id": model_id,
            "label": label,
            "model": model_path,
            "device": str(backend.device),
            "hardware": hardware,
            "params_b": params_b,
            "load_seconds": load_seconds,
            "warmup_seconds": warmup_seconds,
            "weights_gb": weights_gb,
            "peak_gb": peak_gb,
            "summary": summarize_live_model(results),
            "results": results,
            "error": None,
        }
    finally:
        backend.unload()


class PredictionBackend(Protocol):
    def predict(self, query: str, tools: list[dict[str, Any]]) -> dict[str, Any]: ...


def load_cases(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("benchmark dataset is empty")
    seen = set()
    for row in rows:
        required = {"id", "query", "expected_route"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"benchmark row missing {sorted(missing)}: {row}")
        if row["id"] in seen:
            raise ValueError(f"duplicate benchmark id {row['id']!r}")
        seen.add(row["id"])
        if row["expected_route"] not in {"tool", "cloud"}:
            raise ValueError(f"{row['id']}: expected_route must be tool or cloud")
        if row["expected_route"] == "tool" and "expected_tool" not in row:
            raise ValueError(f"{row['id']}: tool route needs expected_tool")
    return rows


def _normalise_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _value_matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        left, right = _normalise_text(expected), _normalise_text(actual)
        return left == right or left in right or right in left
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(
            key in actual and _value_matches(value, actual[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _value_matches(left, right) for left, right in zip(expected, actual)
        )
    return expected == actual


def score_prediction(case: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    calls = prediction.get("calls") or []
    predicted_route = "tool" if calls else "cloud"
    route_correct = predicted_route == case["expected_route"]
    if case["expected_route"] == "cloud":
        tool_correct = None
        arguments_correct = None
        success = route_correct and not prediction.get("error")
    else:
        tool_correct = len(calls) == 1 and calls[0].get("name") == case.get("expected_tool")
        arguments_correct = (
            bool(tool_correct)
            and _value_matches(
                case.get("expected_arguments", {}),
                calls[0].get("arguments", {}),
            )
        )
        success = bool(arguments_correct) and not prediction.get("error")
    return {
        "predicted_route": predicted_route,
        "route_correct": bool(route_correct),
        "tool_correct": tool_correct,
        "arguments_correct": arguments_correct,
        "success": bool(success),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[index], 1)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {
            "n": 0,
            "success_accuracy": None,
            "route_accuracy": None,
            "tool_accuracy": None,
            "argument_accuracy": None,
            "latency_p50_ms": None,
            "latency_p90_ms": None,
            "total_api_cost_usd": 0.0,
            "reported_cost_n": 0,
        }
    tool_rows = [row for row in results if row["expected_route"] == "tool"]
    costs = [row.get("cost_usd") for row in results if row.get("cost_usd") is not None]
    latencies = [
        float(row["latency_ms"]) for row in results if row.get("latency_ms") is not None
    ]
    return {
        "n": len(results),
        "success_accuracy": round(
            sum(row["success"] for row in results) / len(results), 4
        ),
        "route_accuracy": round(
            sum(row["route_correct"] for row in results) / len(results), 4
        ),
        "tool_accuracy": (
            round(sum(bool(row["tool_correct"]) for row in tool_rows) / len(tool_rows), 4)
            if tool_rows else None
        ),
        "argument_accuracy": (
            round(
                sum(bool(row["arguments_correct"]) for row in tool_rows) / len(tool_rows), 4
            )
            if tool_rows else None
        ),
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "latency_p90_ms": _percentile(latencies, 0.90),
        "total_api_cost_usd": round(sum(float(cost) for cost in costs), 8),
        "reported_cost_n": len(costs),
    }


def _result(case: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case["id"],
        "query": case["query"],
        "expected_route": case["expected_route"],
        "expected_tool": case.get("expected_tool"),
        "expected_arguments": case.get("expected_arguments"),
        **prediction,
        **score_prediction(case, prediction),
    }


def run_local(
    cases: list[dict[str, Any]],
    backend: Any,
    tools: list[dict[str, Any]] = PERSONAL_TOOLS,
    progress: bool = False,
    on_result: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    results = []
    for index, case in enumerate(cases, 1):
        started = time.perf_counter()
        calls: list[dict[str, Any]] = []
        output = None
        error = None
        try:
            output = first_assistant_turn(backend.generate(case["query"], tools))
            try:
                calls = parse_tool_calls(output, tools)
                for call in calls:
                    validate_call(call, tools)
            except ParseError:
                calls = []
            except SchemaError as exc:
                calls, error = [], f"SchemaError: {exc}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        prediction = {
            "calls": calls,
            "output": output,
            "error": error,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "cost_usd": 0.0,
        }
        row = _result(case, prediction)
        results.append(row)
        if on_result is not None:
            on_result(index, len(cases), row)
        if progress:
            print(
                f"[local {index}/{len(cases)}] {case['id']}: "
                f"{'correct' if row['success'] else 'wrong'} "
                f"({row['latency_ms'] / 1000:.2f}s)",
                flush=True,
            )
    return results


class OpenRouterToolBaseline:
    """Large-model baseline using OpenRouter's native tool-calling API."""

    def __init__(self, model: str, max_tokens: int = 256):
        from openai import OpenAI

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.model = model
        self.max_tokens = max_tokens
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=key,
            max_retries=2,
            timeout=120,
        )

    def predict(self, query: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
        api_tools, back = to_openai_tools(tools)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": query}],
            tools=api_tools,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=self.max_tokens,
            extra_body={
                "usage": {"include": True},
                "provider": {"require_parameters": True},
            },
        )
        message = response.choices[0].message
        calls = []
        for tool_call in message.tool_calls or []:
            calls.append({
                "name": back.get(tool_call.function.name, tool_call.function.name),
                "arguments": json.loads(tool_call.function.arguments or "{}"),
            })
        usage = response.usage
        usage_extra = getattr(usage, "model_extra", None) or {}
        cost = getattr(usage, "cost", None) or usage_extra.get("cost")
        return {
            "calls": calls,
            "output": message.content,
            "cost_usd": None if cost is None else float(cost),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "provider_model": getattr(response, "model", self.model),
        }


def select_evenly(cases: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Choose a deterministic, workload-spanning subset for capped cloud calls."""
    count = max(0, min(count, len(cases)))
    if count == 0:
        return []
    if count == 1:
        return [cases[0]]
    indices = [round(i * (len(cases) - 1) / (count - 1)) for i in range(count)]
    return [cases[index] for index in dict.fromkeys(indices)]


def run_cloud(
    cases: list[dict[str, Any]],
    backend: PredictionBackend,
    max_calls: int,
    max_cost_usd: float,
    tools: list[dict[str, Any]] = PERSONAL_TOOLS,
    progress: bool = False,
    on_result: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    results = []
    spent = 0.0
    stopped_reason = None
    for case in cases:
        if len(results) >= max_calls:
            stopped_reason = f"maximum cloud calls reached ({max_calls})"
            break
        if spent >= max_cost_usd:
            stopped_reason = (
                "reported cloud cost cap reached ($" + f"{max_cost_usd:.4f})"
            )
            break
        started = time.perf_counter()
        try:
            prediction = backend.predict(case["query"], tools)
            prediction.setdefault("error", None)
        except Exception as exc:
            prediction = {
                "calls": [],
                "output": None,
                "cost_usd": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        prediction["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        row = _result(case, prediction)
        results.append(row)
        if on_result is not None:
            on_result(len(results), len(cases), row)
        if row.get("cost_usd") is not None:
            spent += float(row["cost_usd"])
        if progress:
            cost_text = (
                "unreported"
                if row.get("cost_usd") is None
                else "$" + f"{row['cost_usd']:.6f}"
            )
            print(
                f"[cloud {len(results)}/{len(cases)}] {case['id']}: "
                f"{'correct' if row['success'] else 'wrong'}, {cost_text}",
                flush=True,
            )
    return results, stopped_reason


def simulate_cascade(
    local_results: list[dict[str, Any]],
    cloud_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use cloud only when the local router emits no validated call."""
    local_by_id = {row["id"]: row for row in local_results}
    cascade = []
    for cloud in cloud_results:
        local = local_by_id[cloud["id"]]
        local_has_call = bool(local.get("calls")) and not local.get("error")
        chosen = local if local_has_call else cloud
        cost = 0.0 if local_has_call else cloud.get("cost_usd")
        latency = float(local["latency_ms"])
        if not local_has_call:
            latency += float(cloud["latency_ms"])
        cascade.append({
            **chosen,
            "source": "local" if local_has_call else "cloud_fallback",
            "local_latency_ms": local["latency_ms"],
            "cloud_latency_ms": None if local_has_call else cloud["latency_ms"],
            "latency_ms": round(latency, 1),
            "cost_usd": cost,
        })
    return cascade


def comparison_summary(
    local_results: list[dict[str, Any]],
    cloud_results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not cloud_results:
        return None
    ids = {row["id"] for row in cloud_results}
    local_sample = [row for row in local_results if row["id"] in ids]
    cascade = simulate_cascade(local_results, cloud_results)
    local_summary = summarize(local_sample)
    cloud_summary = summarize(cloud_results)
    cascade_summary = summarize(cascade)
    cloud_cost = cloud_summary["total_api_cost_usd"]
    cascade_cost = cascade_summary["total_api_cost_usd"]
    return {
        "sample_n": len(cloud_results),
        "local_only": local_summary,
        "always_cloud": cloud_summary,
        "cascade": cascade_summary,
        "cascade_cloud_calls": sum(
            row["source"] == "cloud_fallback" for row in cascade
        ),
        "cloud_calls_avoided": sum(row["source"] == "local" for row in cascade),
        "api_cost_saved_usd": round(cloud_cost - cascade_cost, 8),
        "api_cost_reduction": (
            round((cloud_cost - cascade_cost) / cloud_cost, 4)
            if cloud_cost > 0 else None
        ),
        "cascade_results": cascade,
    }


def _device_metadata(local: LocalToolModel) -> dict[str, Any]:
    import torch

    device = str(local.device)
    hardware = torch.cuda.get_device_name(0) if device.startswith("cuda") else device.upper()
    return {
        "device": device,
        "hardware": hardware,
        "cuda_available": torch.cuda.is_available(),
    }


def build_report(
    *,
    data: str,
    local_model: str,
    cloud_model: str | None,
    local_backend: LocalToolModel,
    cases: list[dict[str, Any]],
    local_results: list[dict[str, Any]],
    cloud_results: list[dict[str, Any]] | None,
    cloud_stopped_reason: str | None,
    load_seconds: float,
    warmup_seconds: float,
    max_cloud_calls: int,
    max_cloud_cost_usd: float,
    cloud_max_tokens: int,
) -> dict[str, Any]:
    cloud_opt_in = cloud_results is not None
    cloud_rows = cloud_results or []
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data": data,
        "local_model": local_model,
        "cloud_model": cloud_model if cloud_opt_in else None,
        "device": _device_metadata(local_backend),
        "model_load_seconds": load_seconds,
        "warmup_seconds": warmup_seconds,
        "limits": {
            "local_cases": len(cases),
            "cloud_opt_in": cloud_opt_in,
            "max_cloud_calls": max_cloud_calls,
            "max_cloud_cost_usd": max_cloud_cost_usd,
            "cloud_max_tokens": cloud_max_tokens,
            "cost_cap_note": (
                "The reported-cost cap stops subsequent calls; the hard call cap and token cap "
                "bound usage even when a provider does not report cost."
            ),
        },
        "local": {"summary": summarize(local_results), "results": local_results},
        "cloud": (
            {
                "summary": summarize(cloud_rows),
                "results": cloud_rows,
                "stopped_reason": cloud_stopped_reason,
            }
            if cloud_opt_in
            else None
        ),
        "comparison": comparison_summary(local_results, cloud_rows),
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Merged local checkpoint")
    parser.add_argument("--data", default="demo/data/personal_eval.jsonl")
    parser.add_argument("--out", default="results/demo_benchmark.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="permit the slow CPU path; GPU is required by default",
    )
    parser.add_argument(
        "--cloud",
        action="store_true",
        help="opt in to paid OpenRouter comparison calls",
    )
    parser.add_argument(
        "--cloud-model",
        default=os.environ.get("OPENROUTER_MODEL", "openai/gpt-4.1-mini"),
    )
    parser.add_argument("--max-cloud-calls", type=int, default=10)
    parser.add_argument("--max-cloud-cost-usd", type=float, default=0.05)
    parser.add_argument("--cloud-max-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            "CUDA is not available. Run on a GPU node for a speed benchmark, "
            "or pass --allow-cpu for a deliberately slow CPU measurement."
        )
    cases = load_cases(args.data, args.limit)
    local = LocalToolModel(args.model, max_new_tokens=args.max_new_tokens)
    load_started = time.perf_counter()
    local.load()
    load_seconds = round(time.perf_counter() - load_started, 2)
    warmup_started = time.perf_counter()
    local.generate(cases[0]["query"], PERSONAL_TOOLS)
    warmup_seconds = round(time.perf_counter() - warmup_started, 2)
    local_results = run_local(cases, local, progress=True)

    cloud_results: list[dict[str, Any]] | None = None
    stopped_reason = None
    if args.cloud:
        selected = select_evenly(cases, args.max_cloud_calls)
        cloud = OpenRouterToolBaseline(args.cloud_model, max_tokens=args.cloud_max_tokens)
        cloud_results, stopped_reason = run_cloud(
            selected,
            cloud,
            max_calls=args.max_cloud_calls,
            max_cost_usd=args.max_cloud_cost_usd,
            progress=True,
        )

    report = build_report(
        data=args.data,
        local_model=args.model,
        cloud_model=args.cloud_model if args.cloud else None,
        local_backend=local,
        cases=cases,
        local_results=local_results,
        cloud_results=cloud_results,
        cloud_stopped_reason=stopped_reason,
        load_seconds=load_seconds,
        warmup_seconds=warmup_seconds,
        max_cloud_calls=args.max_cloud_calls,
        max_cloud_cost_usd=args.max_cloud_cost_usd,
        cloud_max_tokens=args.cloud_max_tokens,
    )
    out = write_report(report, args.out)
    print(json.dumps({
        "local": report["local"]["summary"],
        "cloud": None if report["cloud"] is None else report["cloud"]["summary"],
        "comparison": (
            None
            if report["comparison"] is None
            else {
                key: value
                for key, value in report["comparison"].items()
                if key != "cascade_results"
            }
        ),
        "output": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
