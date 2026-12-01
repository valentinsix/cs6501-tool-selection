"""Small-model tool router used by the live local demo.

The local fine-tune sees a selected BFCL-style tool allowlist. Its generated XML
is parsed with the same code used by training/evaluation, validated, and only
then executed. A question that produces no valid call can optionally fall back
to an OpenRouter-hosted chat model.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from toolsel.format import END_OF_TURN, ParseError, parse_tool_calls, render_prompt
from toolsel.schema import SchemaError, validate_call, validate_tool


DEMO_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_run_metrics",
        "description": (
            "Read the recorded evaluation metrics for one experiment run. Use this for BFCL "
            "accuracy, transfer accuracy, V1/V2 validation, latency, memory, or GPU questions. "
            "Common run IDs include v1-r16-e2, v12-r16-e2, xlam5k-r16-lr1e4-e2, "
            "xlam10k-r16-lr1e4-e2, and v1xlam5k-r16-lr1e4-e2."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "run_name": {
                    "type": "string",
                    "description": "Experiment run ID or a short alias such as V1, V12, or xLAM-5K.",
                }
            },
            "required": ["run_name"],
        },
    },
    {
        "name": "compare_runs",
        "description": (
            "Compare the recorded accuracies and efficiency measurements of two experiment runs."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "run_a": {"type": "string", "description": "First experiment run ID or alias."},
                "run_b": {"type": "string", "description": "Second experiment run ID or alias."},
            },
            "required": ["run_a", "run_b"],
        },
    },
    {
        "name": "search_project_files",
        "description": (
            "Search the project's source code and documentation for a topic. Use this for questions "
            "about where something is implemented or discussed."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "query": {"type": "string", "description": "Words or phrase to find in the project."},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching passages to return, from 1 to 12.",
                },
            },
            "required": ["query"],
        },
    },
]

for _tool in DEMO_TOOLS:
    validate_tool(_tool)


RUN_ALIASES = {
    "v1": "v1-r16-e2",
    "v1model": "v1-r16-e2",
    "v12": "v12-r16-e2",
    "v1v2": "v12-r16-e2",
    "v1plusv2": "v12-r16-e2",
    "xlam5k": "xlam5k-r16-lr1e4-e2",
    "xlam10k": "xlam10k-r16-lr1e4-e2",
    "v1xlam5k": "v1xlam5k-r16-lr1e4-e2",
    "v1plusxlam5k": "v1xlam5k-r16-lr1e4-e2",
    "v1xlam10k": "v1xlam10k-r16-lr1e4-e2",
    "v1plusxlam10k": "v1xlam10k-r16-lr1e4-e2",
}

RESULT_PREFIXES = ("bfcl_", "bfclx_", "v1val_", "v2val_", "eff_hf_", "eff_vllm_")
SEARCH_SUFFIXES = {".md", ".py", ".yaml", ".yml", ".tex", ".json"}
SEARCH_EXCLUDED_DIRS = {
    ".git", ".pytest_cache", "__pycache__", "checkpoints", "data", "logs", "node_modules", ".venv"
}
SEARCH_MAX_FILE_BYTES = 1_000_000


def _normalise_run_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower().replace("+", "plus"))


def available_runs(repo_root: Path) -> list[str]:
    """Return run IDs discoverable from the small, committed result summaries."""
    result_dir = repo_root / "results"
    found: set[str] = set()
    if not result_dir.is_dir():
        return []
    for path in result_dir.glob("*.json"):
        for prefix in RESULT_PREFIXES:
            if path.name.startswith(prefix):
                found.add(path.stem[len(prefix):])
                break
    return sorted(found)


def resolve_run_name(value: str, repo_root: Path) -> str:
    """Resolve friendly spelling while rejecting anything outside recorded run IDs."""
    runs = available_runs(repo_root)
    if value in runs:
        return value
    normalised = _normalise_run_name(value)
    alias = RUN_ALIASES.get(normalised)
    if alias in runs:
        return alias
    by_normalised = {_normalise_run_name(run): run for run in runs}
    if normalised in by_normalised:
        return by_normalised[normalised]
    suggestions = ", ".join(runs[:20]) or "none found"
    raise ValueError(f"Unknown run {value!r}. Available runs include: {suggestions}")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    return value if isinstance(value, dict) else None


def _category_scores(data: dict[str, Any] | None) -> dict[str, float]:
    if not data:
        return {}
    return {
        name: values["accuracy"]
        for name, values in data.get("categories", {}).items()
        if isinstance(values, dict) and isinstance(values.get("accuracy"), (int, float))
    }


def get_run_metrics(repo_root: Path, run_name: str) -> dict[str, Any]:
    """Load compact metrics only; large per-example predictions never leave disk."""
    run = resolve_run_name(run_name, repo_root)
    result_dir = repo_root / "results"
    bfcl = _load_json(result_dir / f"bfcl_{run}.json")
    transfer = _load_json(result_dir / f"bfclx_{run}.json")
    v1 = _load_json(result_dir / f"v1val_{run}.json")
    v2 = _load_json(result_dir / f"v2val_{run}.json")
    efficiency = {
        mode: _load_json(result_dir / f"eff_{mode}_{run}.json")
        for mode in ("hf", "vllm")
    }
    efficiency = {key: value for key, value in efficiency.items() if value}
    result: dict[str, Any] = {"run": run}
    if bfcl:
        result["bfcl_main"] = {
            "mean_accuracy": bfcl.get("mean_accuracy"),
            "categories": _category_scores(bfcl),
        }
    if transfer:
        result["bfcl_transfer"] = {
            "mean_accuracy": transfer.get("mean_accuracy"),
            "categories": _category_scores(transfer),
        }
    validation: dict[str, Any] = {}
    if v1:
        validation["v1"] = v1.get("overall", {})
    if v2:
        validation["v2"] = v2.get("overall", {})
    if validation:
        result["validation"] = validation
    if efficiency:
        result["efficiency"] = efficiency
    if len(result) == 1:
        raise ValueError(f"No recorded metrics found for {run!r}")
    return result


def _metric_rows(metrics: dict[str, Any]) -> dict[str, float]:
    rows: dict[str, float] = {}
    for key, label in (("bfcl_main", "BFCL main"), ("bfcl_transfer", "BFCL transfer")):
        value = metrics.get(key, {}).get("mean_accuracy")
        if isinstance(value, (int, float)):
            rows[label] = float(value)
    for split in ("v1", "v2"):
        value = metrics.get("validation", {}).get(split, {}).get("exact")
        if isinstance(value, (int, float)):
            rows[f"{split.upper()} validation"] = float(value)
    return rows


def compare_runs(repo_root: Path, run_a: str, run_b: str) -> dict[str, Any]:
    a = get_run_metrics(repo_root, run_a)
    b = get_run_metrics(repo_root, run_b)
    a_rows, b_rows = _metric_rows(a), _metric_rows(b)
    comparison = []
    for metric in sorted(set(a_rows) | set(b_rows)):
        av, bv = a_rows.get(metric), b_rows.get(metric)
        comparison.append({
            "metric": metric,
            "run_a": av,
            "run_b": bv,
            "delta_b_minus_a": None if av is None or bv is None else bv - av,
        })
    return {"run_a": a["run"], "run_b": b["run"], "comparison": comparison,
            "efficiency_a": a.get("efficiency", {}), "efficiency_b": b.get("efficiency", {})}


def search_project_files(repo_root: Path, query: str, max_results: int = 8) -> dict[str, Any]:
    """Bounded text search over allowlisted project files; never invokes a shell."""
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty")
    max_results = max(1, min(int(max_results), 12))
    tokens = [token for token in re.findall(r"[a-z0-9_.-]+", query.lower()) if len(token) > 1]
    if not tokens:
        raise ValueError("Search query needs at least one word")
    matches: list[dict[str, Any]] = []
    root = repo_root.resolve()
    def contains(token: str, text: str) -> bool:
        # Treat decontamination/decontaminated/decontaminates as the same search concept.
        stem = token[:10] if len(token) > 10 else token
        return stem in text

    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in SEARCH_SUFFIXES:
            continue
        rel = path.relative_to(root)
        if any(part in SEARCH_EXCLUDED_DIRS or part.startswith(".") for part in rel.parts):
            continue
        try:
            if path.stat().st_size > SEARCH_MAX_FILE_BYTES:
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        whole_file = "\n".join(lines).lower()
        coverage = sum(contains(token, whole_file) for token in tokens)
        support_file_penalty = 5 if rel.parts and rel.parts[0] in {"demo", "tests"} else 0
        for line_no, line in enumerate(lines, 1):
            low = line.lower()
            hits = sum(contains(token, low) for token in tokens)
            if not hits:
                continue
            score = hits + 2 * coverage + (3 if query.lower() in low else 0) - support_file_penalty
            matches.append({
                "path": rel.as_posix(), "line": line_no, "text": line.strip()[:300], "score": score
            })
    matches.sort(key=lambda row: (-row["score"], row["path"], row["line"]))
    for row in matches:
        row.pop("score", None)
    return {"query": query, "matches": matches[:max_results], "searched_files": True}


def execute_tool(repo_root: Path, call: dict[str, Any]) -> dict[str, Any]:
    """Execute one validated, allowlisted call."""
    validate_call(call, DEMO_TOOLS)
    name, args = call["name"], call["arguments"]
    if name == "get_run_metrics":
        return get_run_metrics(repo_root, args["run_name"])
    if name == "compare_runs":
        return compare_runs(repo_root, args["run_a"], args["run_b"])
    if name == "search_project_files":
        return search_project_files(repo_root, args["query"], args.get("max_results", 8))
    raise ValueError(f"Tool {name!r} is not allowlisted")


def _pct(value: Any) -> str:
    return "—" if not isinstance(value, (int, float)) else f"{100 * value:.1f}%"


def format_tool_answer(call: dict[str, Any], result: dict[str, Any]) -> str:
    """Turn deterministic tool output into concise, presentation-ready Markdown."""
    if call["name"] == "get_run_metrics":
        lines = [f"**{result['run']}**"]
        if "bfcl_main" in result:
            lines.append(f"- BFCL main: **{_pct(result['bfcl_main'].get('mean_accuracy'))}**")
        if "bfcl_transfer" in result:
            lines.append(f"- BFCL transfer: **{_pct(result['bfcl_transfer'].get('mean_accuracy'))}**")
        for split, values in result.get("validation", {}).items():
            lines.append(f"- {split.upper()} held-out validation: **{_pct(values.get('exact'))}**")
        for mode, values in result.get("efficiency", {}).items():
            details = []
            if "latency_p50_s" in values:
                details.append(f"median latency: {values['latency_p50_s']:.3f}s")
            if "output_tokens_per_s" in values:
                details.append(f"throughput: {values['output_tokens_per_s']} tok/s")
            if "peak_gb" in values:
                details.append(f"peak memory: {values['peak_gb']} GB")
            if "gpu" in values:
                details.append(f"GPU: {values['gpu']}")
            if details:
                lines.append(f"- {mode.upper()} efficiency — " + ", ".join(details))
        return "\n".join(lines)
    if call["name"] == "compare_runs":
        lines = [f"**{result['run_a']} vs. {result['run_b']}**", "", "| Metric | First | Second | Δ |",
                 "|---|---:|---:|---:|"]
        for row in result["comparison"]:
            delta = row["delta_b_minus_a"]
            delta_text = "—" if delta is None else f"{100 * delta:+.1f} pp"
            lines.append(f"| {row['metric']} | {_pct(row['run_a'])} | {_pct(row['run_b'])} | {delta_text} |")
        return "\n".join(lines)
    if call["name"] == "search_project_files":
        matches = result["matches"]
        if not matches:
            return f"No project text matched **{result['query']}**."
        lines = [f"Found {len(matches)} project passages for **{result['query']}**:"]
        lines.extend(f"- `{row['path']}:{row['line']}` — {row['text']}" for row in matches)
        return "\n".join(lines)
    return json.dumps(result, indent=2)


def first_assistant_turn(text: str) -> str:
    """Discard accidental continuation into later chat turns after the first answer."""
    if END_OF_TURN not in text:
        return text
    return text.split(END_OF_TURN, 1)[0] + END_OF_TURN


class LocalBackend(Protocol):
    def generate(self, query: str, tools: list[dict[str, Any]]) -> str: ...


class CloudBackend(Protocol):
    def respond(self, query: str) -> str: ...


class LocalToolModel:
    """Lazy Hugging Face backend for a local checkpoint or approved Hub model."""

    def __init__(
        self,
        model_path: str | Path,
        max_new_tokens: int = 192,
        allow_remote: bool = False,
    ):
        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens
        self.allow_remote = allow_remote
        self.model = None
        self.tokenizer = None
        self.device = None

    def load(self) -> None:
        if self.model is not None:
            return
        # Import the concrete auto modules directly. Transformers' top-level lazy
        # exports can race with Streamlit reruns and intermittently hide these names.
        from transformers.models.auto.modeling_auto import AutoModelForImageTextToText
        from transformers.models.auto.tokenization_auto import AutoTokenizer
        import torch

        path = Path(self.model_path).expanduser()
        if path.exists():
            source: str | Path = path
        elif self.allow_remote:
            source = self.model_path
        else:
            raise FileNotFoundError(f"Local checkpoint not found: {path}")
        if torch.cuda.is_available():
            device = torch.device("cuda")
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device, dtype = torch.device("mps"), torch.float16
        else:
            device, dtype = torch.device("cpu"), torch.float32
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForImageTextToText.from_pretrained(source, dtype=dtype)
        model.to(device).eval()
        self.tokenizer, self.model, self.device = tokenizer, model, device

    def unload(self) -> None:
        """Release model references and return cached accelerator memory."""
        self.model = None
        self.tokenizer = None
        self.device = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, query: str, tools: list[dict[str, Any]]) -> str:
        self.load()
        import torch

        prompt = render_prompt(self.tokenizer, query, tools)
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        eos_ids = []
        for token_id in (self.tokenizer.eos_token_id,
                         self.tokenizer.convert_tokens_to_ids(END_OF_TURN)):
            if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
                eos_ids.append(token_id)
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=eos_ids or self.tokenizer.eos_token_id,
            )
        generated = output[0, encoded["input_ids"].shape[1]:]
        return first_assistant_turn(self.tokenizer.decode(generated, skip_special_tokens=False))


class OpenRouterFallback:
    def __init__(self, model: str | None = None):
        from openai import OpenAI

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.model = model or os.environ.get("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=120)

    def respond(self, query: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer helpfully and concisely. You are the larger cloud fallback in a "
                        "local small-model orchestration demo."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.2,
            max_tokens=500,
        )
        return response.choices[0].message.content or "The cloud model returned an empty response."


@dataclass
class AgentResult:
    route: str
    answer: str
    local_latency_ms: float
    total_latency_ms: float
    cloud_latency_ms: float | None = None
    fallback_reason: str | None = None
    model_output: str | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DemoAgent:
    """Route one question locally and use the cloud only when no valid tool call survives."""

    def __init__(
        self,
        repo_root: str | Path,
        local: LocalBackend,
        cloud: CloudBackend | None = None,
        max_calls: int = 3,
        tools: list[dict[str, Any]] | None = None,
        executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        formatter: Callable[[dict[str, Any], dict[str, Any]], str] | None = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.local, self.cloud, self.max_calls = local, cloud, max_calls
        self.tools = tools if tools is not None else DEMO_TOOLS
        self.executor = executor or (lambda call: execute_tool(self.repo_root, call))
        self.formatter = formatter or format_tool_answer

    def ask(self, query: str) -> AgentResult:
        started = time.perf_counter()
        local_started = time.perf_counter()
        model_output: str | None = None
        reason: str | None = None
        try:
            model_output = first_assistant_turn(self.local.generate(query, self.tools))
            local_ms = (time.perf_counter() - local_started) * 1000
            calls = parse_tool_calls(model_output, self.tools)
            if len(calls) > self.max_calls:
                raise SchemaError(f"model requested {len(calls)} calls; limit is {self.max_calls}")
            for call in calls:
                validate_call(call, self.tools)
            results = [self.executor(call) for call in calls]
            answer = "\n\n".join(
                self.formatter(call, result) for call, result in zip(calls, results)
            )
            return AgentResult(
                route="local", answer=answer, local_latency_ms=round(local_ms, 1),
                total_latency_ms=round((time.perf_counter() - started) * 1000, 1),
                model_output=model_output, calls=calls, tool_results=results,
            )
        except ParseError as exc:
            local_ms = (time.perf_counter() - local_started) * 1000
            reason = f"Local model selected no valid tool ({exc})."
        except (SchemaError, ValueError, OSError, json.JSONDecodeError) as exc:
            local_ms = (time.perf_counter() - local_started) * 1000
            reason = f"Local tool request was rejected ({exc})."
        except Exception as exc:
            local_ms = (time.perf_counter() - local_started) * 1000
            reason = f"Local model was unavailable ({type(exc).__name__}: {exc})."

        if self.cloud is None:
            return AgentResult(
                route="unavailable",
                answer=(reason + " Cloud fallback is disabled; set OPENROUTER_API_KEY to enable it."),
                local_latency_ms=round(local_ms, 1),
                total_latency_ms=round((time.perf_counter() - started) * 1000, 1),
                fallback_reason=reason, model_output=model_output,
            )
        cloud_started = time.perf_counter()
        try:
            answer = self.cloud.respond(query)
            cloud_ms = (time.perf_counter() - cloud_started) * 1000
            return AgentResult(
                route="cloud", answer=answer, local_latency_ms=round(local_ms, 1),
                cloud_latency_ms=round(cloud_ms, 1),
                total_latency_ms=round((time.perf_counter() - started) * 1000, 1),
                fallback_reason=reason, model_output=model_output,
            )
        except Exception as exc:
            cloud_ms = (time.perf_counter() - cloud_started) * 1000
            return AgentResult(
                route="unavailable", answer=f"{reason} Cloud fallback failed ({type(exc).__name__}: {exc}).",
                local_latency_ms=round(local_ms, 1), cloud_latency_ms=round(cloud_ms, 1),
                total_latency_ms=round((time.perf_counter() - started) * 1000, 1),
                fallback_reason=reason, model_output=model_output,
            )


def default_model_path(repo_root: str | Path) -> Path:
    """Prefer an explicit setting, then common repo/Rivanna checkpoint locations."""
    root = Path(repo_root).resolve()
    candidates = []
    if os.environ.get("TOOLSEL_MODEL_PATH"):
        candidates.append(Path(os.environ["TOOLSEL_MODEL_PATH"]).expanduser())
    candidates.extend([
        root / "checkpoints" / "v12-r16-e2" / "merged",
        Path(f"/scratch/{os.environ.get('USER', 'user')}/cs6501/checkpoints/v12-r16-e2/merged"),
    ])
    return next((path for path in candidates if path.exists()), candidates[0])
