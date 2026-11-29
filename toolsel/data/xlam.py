"""Convert and curate Salesforce xLAM function-calling data for this project."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from toolsel.data.dedup import MinHashIndex, normalize, word_ngrams
from toolsel.data.pipeline import load_bfcl, name_key, read_jsonl, write_jsonl
from toolsel.schema import SchemaError, validate_call, validate_tool, value_matches


class ConversionError(ValueError):
    pass


_MISSING = object()


def _clean_schema(value):
    """Canonical tool schema for leakage checks; ignore names and source defaults."""
    if isinstance(value, dict):
        return {k: _clean_schema(v) for k, v in value.items() if k != "default"}
    if isinstance(value, list):
        return sorted((_clean_schema(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    return value


def tool_schema_fingerprint(tool: dict) -> str:
    return json.dumps(_clean_schema(tool.get("parameters", {})), sort_keys=True,
                      separators=(",", ":"))


def _value_stated(value, query: str) -> bool:
    """Conservative lexical evidence that a default-valued optional argument was requested."""
    value_words = set(re.findall(r"[a-z0-9]+", json.dumps(value, ensure_ascii=False).lower()))
    query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    return bool(value_words) and value_words <= query_words


def _base_type(type_text: str) -> str:
    return re.split(r",\s*(?:optional|default\b)", type_text, maxsplit=1)[0].strip()


def convert_type(type_text: str) -> dict:
    """Convert the finite set of Python-ish xLAM types to BFCL types."""
    text = _base_type(type_text)
    scalars = {"str": "string", "int": "integer", "float": "float", "bool": "boolean"}
    if text in scalars:
        return {"type": scalars[text]}
    if text in ("list", "List", "set"):
        return {"type": "array", "items": {"type": "any"}}
    if text == "Dict":
        return {"type": "dict"}
    if text.startswith("Callable"):
        raise ConversionError(f"unsupported callable type: {type_text}")
    if text.startswith("List[") and text.endswith("]"):
        inner = text[5:-1].strip()
        if inner == "Union[int, float]":
            item = {"type": "float"}
        else:
            item = convert_type(inner)
        return {"type": "array", "items": item}
    if text.startswith("Tuple[") and text.endswith("]"):
        items = [part.strip() for part in text[6:-1].split(",")]
        converted = [convert_type(item) for item in items]
        item = converted[0] if converted and all(x == converted[0] for x in converted) else {"type": "any"}
        return {"type": "tuple", "items": item}
    raise ConversionError(f"unsupported type: {type_text}")


def _parse_default(type_text: str):
    match = re.search(r"default\s*=?\s*(.+)$", type_text)
    if not match:
        return None, False
    raw = match.group(1).strip()
    try:
        return ast.literal_eval(raw), True
    except (ValueError, SyntaxError):
        return raw.strip("'\""), True


def convert_tool(tool: dict) -> dict:
    properties, required = {}, []
    for param_name, old in tool.get("parameters", {}).items():
        type_text = old.get("type", "")
        spec = convert_type(type_text)
        spec["description"] = str(old.get("description", ""))
        default = old.get("default", _MISSING)
        if default is _MISSING:
            parsed, found = _parse_default(type_text)
            default = parsed if found else _MISSING
        # xLAM contains many malformed defaults (e.g. "Darwin" for an integer).
        if default is not _MISSING and value_matches(default, spec):
            spec["default"] = default
        properties[param_name] = spec
        if "optional" not in type_text.lower():
            required.append(param_name)
    converted = {
        "name": tool["name"].strip(),
        "description": str(tool.get("description") or f"Call {tool['name']}.").strip(),
        "parameters": {"type": "dict", "properties": properties, "required": required},
    }
    validate_tool(converted, strict=True)
    return converted


def convert_row(raw: dict, max_tools: int = 6, max_calls: int = 4, max_chars: int = 7000) -> dict:
    query = raw.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ConversionError("missing query")
    try:
        old_tools = json.loads(raw["tools"])
        calls = json.loads(raw["answers"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ConversionError(f"invalid encoded JSON: {exc}") from exc
    if not isinstance(old_tools, list) or not 1 <= len(old_tools) <= max_tools:
        raise ConversionError("tool count")
    if not isinstance(calls, list) or not 1 <= len(calls) <= max_calls:
        raise ConversionError("call count")
    tool_names = [tool.get("name") for tool in old_tools]
    if len(tool_names) != len(set(tool_names)):
        raise ConversionError("duplicate tool name")
    tools = [convert_tool(tool) for tool in old_tools]
    tool_by_name = {tool["name"]: tool for tool in tools}
    for call in calls:
        validate_call(call, tools)
        target = tool_by_name[call["name"]]
        required = set(target["parameters"].get("required", []))
        for name, value in call["arguments"].items():
            spec = target["parameters"]["properties"][name]
            if (name not in required and "default" in spec and value == spec["default"]
                    and not _value_stated(value, query)):
                raise ConversionError("unstated optional default")
    size = len(query) + len(json.dumps(tools, ensure_ascii=False)) + len(json.dumps(calls, ensure_ascii=False))
    if size > max_chars:
        raise ConversionError("character length")
    names = {call["name"] for call in calls}
    if len(calls) == 1:
        kind = "single"
    elif len(names) == 1:
        kind = "parallel_same"
    else:
        kind = "parallel_multiple"
    row = {
        "id": f"xlam-{raw['id']}", "source": "xlam-function-calling-60k",
        "domain": "public_xlam", "family_id": f"xlam/{raw['id']}",
        "tools": tools, "query": query.strip(), "calls": calls,
        "kind": kind, "n_tools": len(tools), "n_calls": len(calls),
        "gen_version": "xlam-60k",
    }
    if len(calls) == 1:
        row["target"] = calls[0]
    return row


def _reference_data(bfcl_dir: Path, prior_paths: list[Path]) -> dict:
    bfcl_queries, bfcl_names = load_bfcl(bfcl_dir, "all")
    bfcl_tools = [tool for path in sorted(bfcl_dir.glob("BFCL_v4_*.json"))
                  for row in read_jsonl(path) for tool in row["function"]]
    prior_rows = [row for path in prior_paths for row in read_jsonl(path)]
    prior_tools = [tool for row in prior_rows for tool in row["tools"]]
    return {
        "bfcl_queries": bfcl_queries,
        "bfcl_names": bfcl_names,
        "bfcl_descriptions": {tool.get("description", "") for tool in bfcl_tools
                              if tool.get("description", "").strip()},
        "bfcl_schemas": {tool_schema_fingerprint(tool) for tool in bfcl_tools},
        "prior_queries": [row["query"] for row in prior_rows],
        "prior_names": {name_key(tool["name"]) for tool in prior_tools},
        "prior_descriptions": {tool.get("description", "") for tool in prior_tools
                               if tool.get("description", "").strip()},
    }


def _text_index(texts) -> tuple[set[str], MinHashIndex]:
    exact, index = set(), MinHashIndex()
    for i, text in enumerate(sorted(set(texts))):
        exact.add(normalize(text))
        index.add(i, text)
    return exact, index


def curate(rows: list[dict], refs: dict, bfcl_threshold: float = 0.5,
           description_threshold: float = 0.8,
           dedup_threshold: float = 0.8) -> tuple[list[dict], Counter]:
    stats = Counter(input=len(rows))
    bfcl_index, prior_index = MinHashIndex(), MinHashIndex()
    bfcl_desc_exact, bfcl_desc_index = _text_index(refs["bfcl_descriptions"])
    prior_desc_exact, prior_desc_index = _text_index(refs["prior_descriptions"])
    bfcl_8grams = set()
    for i, query in enumerate(refs["bfcl_queries"]):
        bfcl_index.add(i, query)
        bfcl_8grams |= word_ngrams(query, 8)
    for i, query in enumerate(refs["prior_queries"]):
        prior_index.add(i, query)

    kept, seen_exact, own_index = [], set(), MinHashIndex()
    for row in rows:
        tool_names = {name_key(tool["name"]) for tool in row["tools"]}
        descriptions = [tool.get("description", "") for tool in row["tools"]]
        query = row["query"]
        nq = normalize(query)
        if tool_names & refs["bfcl_names"]:
            stats["drop_bfcl_tool_name"] += 1
        elif any(normalize(desc) in bfcl_desc_exact for desc in descriptions):
            stats["drop_bfcl_description_exact"] += 1
        elif any(bfcl_desc_index.query(desc, description_threshold) for desc in descriptions):
            stats["drop_bfcl_description_near"] += 1
        elif any(tool_schema_fingerprint(tool) in refs["bfcl_schemas"] for tool in row["tools"]):
            stats["drop_bfcl_schema_exact"] += 1
        elif word_ngrams(query, 8) & bfcl_8grams:
            stats["drop_bfcl_8gram"] += 1
        elif bfcl_index.query(query, bfcl_threshold):
            stats["drop_bfcl_near_dup"] += 1
        elif tool_names & refs["prior_names"]:
            stats["drop_v1_v2_tool_name"] += 1
        elif any(normalize(desc) in prior_desc_exact for desc in descriptions):
            stats["drop_v1_v2_description_exact"] += 1
        elif any(prior_desc_index.query(desc, description_threshold) for desc in descriptions):
            stats["drop_v1_v2_description_near"] += 1
        elif prior_index.query(query, dedup_threshold):
            stats["drop_v1_v2_near_dup"] += 1
        elif nq in seen_exact:
            stats["drop_exact_dup"] += 1
        elif own_index.query(query, dedup_threshold):
            stats["drop_near_dup"] += 1
        else:
            seen_exact.add(nq)
            own_index.add(row["id"], query)
            kept.append(row)
    stats["kept"] = len(kept)
    return kept, stats


def _rank(seed: int, row: dict) -> str:
    return hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()


SAMPLE_WEIGHTS = {
    "single_multi_tool": 0.60,
    "single_one_tool": 0.10,
    "parallel_multiple": 0.20,
    "parallel_same": 0.10,
}


def sample_stratum(row: dict) -> str:
    if row["kind"] == "single":
        return "single_multi_tool" if row["n_tools"] > 1 else "single_one_tool"
    return row["kind"]


def _select_nested(rows: list[dict], sizes: list[int], seed: int) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[sample_stratum(row)].append(row)
    for group in groups.values():
        group.sort(key=lambda row: _rank(seed, row))
    results = {}
    for size in sizes:
        exact = {key: size * weight for key, weight in SAMPLE_WEIGHTS.items()}
        quota = {key: int(value) for key, value in exact.items()}
        remaining = size - sum(quota.values())
        order = sorted(SAMPLE_WEIGHTS, key=lambda k: (-(exact[k] - quota[k]), k))
        for key in order[:remaining]:
            quota[key] += 1
        short = {key: (quota[key], len(groups[key])) for key in quota if quota[key] > len(groups[key])}
        if short:
            raise ConversionError(f"insufficient rows for balanced sample: {short}")
        chosen = {row["id"] for key, group in groups.items() for row in group[:quota[key]]}
        results[size] = [row for row in rows if row["id"] in chosen]
    return results


def _describe(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "kind": dict(sorted(Counter(row["kind"] for row in rows).items())),
        "n_tools": dict(sorted(Counter(row["n_tools"] for row in rows).items())),
        "n_calls": dict(sorted(Counter(row["n_calls"] for row in rows).items())),
        "sample_stratum": dict(sorted(Counter(sample_stratum(row) for row in rows).items())),
    }


def _source_provenance(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = path.parent / ".cache" / "huggingface" / "download" / f"{path.name}.metadata"
    revision = metadata.read_text().splitlines()[0] if metadata.exists() else None
    return {
        "path": str(path), "sha256": digest.hexdigest(),
        "hf_repo": "Salesforce/xlam-function-calling-60k",
        "hf_revision": revision, "license": "CC-BY-4.0",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out-dir", default="data/gen/xlam")
    ap.add_argument("--bfcl-dir", default="data/bfcl")
    ap.add_argument("--prior", nargs="*", default=["data/gen/v1/train.jsonl", "data/gen/v2/train.jsonl"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[5000, 10000])
    ap.add_argument("--seed", type=int, default=6501)
    ap.add_argument("--max-tools", type=int, default=6)
    ap.add_argument("--max-calls", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=7000)
    args = ap.parse_args()

    raw_path = Path(args.raw)
    raw_rows = json.load(raw_path.open())
    converted, rejects = [], Counter()
    for raw in raw_rows:
        try:
            converted.append(convert_row(raw, args.max_tools, args.max_calls, args.max_chars))
        except (ConversionError, SchemaError) as exc:
            message = str(exc)
            if "missing required arguments" in message:
                message = "missing required arguments"
            elif "argument " in message and "does not match" in message:
                message = "argument type mismatch"
            rejects[message] += 1

    refs = _reference_data(Path(args.bfcl_dir), [Path(path) for path in args.prior])
    curated, decontam = curate(converted, refs)
    subsets = _select_nested(curated, sorted(set(args.sizes)), args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for size, rows in subsets.items():
        path = out_dir / f"train_{size // 1000}k.jsonl"
        write_jsonl(path, rows)
        outputs[str(size)] = {"path": str(path), **_describe(rows)}
    manifest = {
        "source": _source_provenance(raw_path), "seed": args.seed,
        "filters": {"max_tools": args.max_tools, "max_calls": args.max_calls,
                    "max_chars": args.max_chars, "bfcl_similarity": 0.5,
                    "description_similarity": 0.8, "dedup_similarity": 0.8},
        "sampling_weights": SAMPLE_WEIGHTS,
        "raw": len(raw_rows), "converted": len(converted),
        "conversion_rejects": dict(rejects.most_common()),
        "decontamination": dict(decontam), "eligible": _describe(curated),
        "subsets": outputs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
