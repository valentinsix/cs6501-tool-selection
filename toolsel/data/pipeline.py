"""Synthetic tool-selection data pipeline.

Stages (each writes a file in out_dir and is skipped if that file exists, unless --force):
  tools     teacher designs families of related functions per domain/service -> tools.jsonl
  examples  sample candidate sets (hard / random distractors); teacher writes the request
            and gold arguments under a per-example JSON schema    -> examples_raw.jsonl
            kinds (cfg kind_mix, v2+): single call (value_style verbatim | normalize),
            parallel (2-3 calls, same or different functions), none (no tool fits -> text reply)
  verify    strict validation + blind solve by the teacher in the exact eval format;
            keep only examples it reproduces                       -> examples_verified.jsonl
  build     dedup, BFCL decontamination, family-held-out split     -> train.jsonl, val.jsonl,
                                                                      manifest.json

Usage:
  python -m toolsel.data.pipeline --config configs/data_v1.yaml [--stage all|tools|...]
         [--n-examples N] [--out-dir DIR] [--force]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import yaml

from toolsel.data.dedup import MinHashIndex, normalize, word_ngrams
from toolsel.data.domains import DOMAINS, NAMING_STYLES, REQUEST_STYLES
from toolsel.schema import SchemaError, validate_call, validate_tool

STAGES = ["tools", "examples", "verify", "build"]


# ------------------------------------------------------------------ io helpers

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(path)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def example_calls(ex) -> list[dict]:
    """Gold calls of an example: [] for kind "none"; v1 rows only have "target"."""
    return ex["calls"] if "calls" in ex else [ex["target"]]


# ------------------------------------------------------------------ stage: tools

_PARAM_JS = {
    "type": "object",
    "properties": {
        "type": {"enum": ["string", "integer", "float", "boolean", "array", "dict"]},
        "description": {"type": "string"},
        "enum": {"type": "array", "items": {"type": "string"}},
        "items": {"type": "object", "properties": {"type": {"enum": ["string", "integer", "float"]}},
                  "required": ["type"]},
    },
    "required": ["type", "description"],
}
_FUNCTION_JS = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "description": {"type": "string"},
        "parameters": {
            "type": "object",
            "properties": {
                "type": {"const": "dict"},
                "properties": {"type": "object", "additionalProperties": _PARAM_JS},
                "required": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["type", "properties", "required"],
        },
    },
    "required": ["name", "description", "parameters"],
}
FAMILY_JS = {
    "type": "object",
    "properties": {"service": {"type": "string"},
                   "functions": {"type": "array", "items": _FUNCTION_JS}},
    "required": ["service", "functions"],
}

FAMILY_PROMPT = """You are designing realistic API function definitions for a function-calling dataset.

Domain: {domain}
Service area: {service}
Variant: {variant} (invent a specific, plausible product or company in this area; make it different from other variants)

Design a family of {k} closely related functions that this service exposes, e.g. variations of search / get details / create / update / cancel / list / check status. The functions must be similar enough to be confusable (overlapping vocabulary and parameters), but each must have a clearly distinct purpose that a careful reader can tell apart from its description.

Rules:
- Function names use {naming}. Names must be unique within the family.
- Each function has 1 to 6 parameters. Use types string, integer, float, boolean, array (with "items") or dict; mostly string/integer/float/boolean.
- List required parameters in "required"; other parameters are optional. When an optional parameter has a default, say so in its description (e.g. "Default is 'economy'.").
- Use "enum" for categorical string parameters with a small fixed set of values.
- Descriptions are concise (one sentence for functions, a short phrase for parameters) and specify formats where relevant (e.g. "Date in YYYY-MM-DD format", "IATA airport code").
- "parameters" has "type": "dict".

{avoid}Return JSON: {{"service": <product name>, "functions": [...]}}."""


def sanitize_parameters(params: dict) -> dict:
    """Undo artifacts of strict JSON-schema decoding, which makes every schema field mandatory:
    empty enums, `items` on non-arrays, enums on non-string types (e.g. ["true", "false"])."""
    props = {}
    for k, spec in params.get("properties", {}).items():
        spec = dict(spec)
        if spec.get("type") not in ("array", "tuple"):
            spec.pop("items", None)
        if not spec.get("enum") or spec.get("type") != "string":
            spec.pop("enum", None)
        props[k] = spec
    return {"type": "dict", "properties": props,
            "required": [r for r in params.get("required", []) if r in props]}


def stage_tools(cfg, rng: random.Random, teacher):
    # v2+: new families must not reuse earlier versions' function names or products
    seen_names, products = set(), {}
    for path in cfg.get("exclude_tools_from", []):
        for fam in read_jsonl(path):
            seen_names.update(name_key(f["name"]) for f in fam["functions"])
            products.setdefault((fam["domain"], fam["service"]), []).append(
                f'{fam["product"]} ({", ".join(f["name"] for f in fam["functions"])})')
    offset = cfg.get("family_variant_offset", 0)
    jobs = []
    styles = list(NAMING_STYLES)
    for domain, services in DOMAINS.items():
        for service in services:
            for v in range(cfg["families_per_service"]):
                k = rng.randint(3, 6)
                style = rng.choice(styles)
                jobs.append({"domain": domain, "service": service, "variant": offset + v + 1, "k": k,
                             "naming_style": style})

    def avoid(j):
        prev = products.get((j["domain"], j["service"]))
        return (f"These products already exist; invent a different one and do not reuse any of their "
                f"function names: {'; '.join(prev)}.\n\n") if prev else ""
    prompts = [FAMILY_PROMPT.format(domain=j["domain"], service=j["service"], variant=j["variant"],
                                    k=j["k"], naming=NAMING_STYLES[j["naming_style"]], avoid=avoid(j))
               for j in jobs]
    log(f"tools: generating {len(jobs)} families")
    outs = teacher.generate_json(prompts, FAMILY_JS, temperature=1.0, max_tokens=3072,
                                 seed=cfg["seed"])
    families, stats, rejects = [], Counter(), []
    for j, out in zip(jobs, outs):
        if out is None:
            stats["family_unparseable"] += 1
            continue
        funcs = []
        for fn in out["functions"]:
            fn = {"name": fn["name"].strip(), "description": fn["description"].strip(),
                  "parameters": sanitize_parameters(fn["parameters"])}
            n_params = len(fn["parameters"].get("properties", {}))
            try:
                validate_tool(fn, strict=True)
            except SchemaError as e:
                stats["function_invalid"] += 1
                rejects.append({"reason": f"invalid: {e}", "function": fn})
                continue
            if not 1 <= n_params <= 8 or name_key(fn["name"]) in seen_names:
                stats["function_rejected"] += 1
                rejects.append({"reason": "n_params" if name_key(fn["name"]) not in seen_names
                                else "duplicate_name", "function": fn})
                continue
            seen_names.add(name_key(fn["name"]))
            funcs.append(fn)
        if len(funcs) < 3:
            stats["family_too_small"] += 1
            continue
        stats["functions"] += len(funcs)
        families.append({"family_id": f"{j['domain']}/{cfg.get('family_id_prefix', '')}{len(families):04d}",
                         "domain": j["domain"],
                         "service": j["service"], "product": out["service"],
                         "naming_style": j["naming_style"], "functions": funcs})
    log(f"tools: kept {len(families)} families; {dict(stats)}")
    return families, dict(stats), rejects


# ------------------------------------------------------------------ stage: examples

def to_jsonschema(spec: dict) -> dict:
    t = spec.get("type")
    if t == "string":
        js = {"type": "string"}
        if "enum" in spec:
            js = {"enum": spec["enum"]}
        return js
    if t == "integer":
        return {"type": "integer"}
    if t in ("float", "number"):
        return {"type": "number"}
    if t == "boolean":
        return {"type": "boolean"}
    if t in ("array", "tuple"):
        return {"type": "array", "items": to_jsonschema(spec["items"]) if "items" in spec else {}}
    if t in ("dict", "object"):
        return {"type": "object"}
    return {}


EXAMPLE_PROMPT = """You are creating training data for a function-calling assistant.

Available functions:
{tools}

Target function: `{target}`

Write ONE realistic user request that can only be fulfilled by calling `{target}`, and NOT any of the other available functions, even though some may be similar. Make the distinction clear through what the user wants. Do not mention function names or parameter names.

Arguments: give values for exactly these parameters of `{target}`: {keys}.
- The request must state (or make unambiguous) every one of these values, and must not provide information for any other parameter.
- Choose concrete, realistic and varied values (people, places, products, dates, quantities...).
{value_rules}- Do not mention anything that would suggest a value for a parameter that is not in the list above (e.g. do not ask for "the episode list" if `include_episodes` is not listed).

Style of the request: {style}.

Return JSON with "arguments" first, then "query"."""

VALUE_RULES = {
    "verbatim": """- Write each argument value exactly as the function expects it (right unit, format or enum value). If a value needs a specific format (a date, a code, an id), the user should state it explicitly so that it maps to the argument without guessing.
- String values (names, ids, codes, free text) must appear verbatim in the request; keep free-text values short. Only enum values and formatted values (dates, units) may be phrased differently.
""",
    # v2: real APIs expect canonical values that users rarely type (BFCL Live errors)
    "normalize": """- The user talks naturally, the way people really write; each argument is the exact canonical value the function expects. Where a parameter description asks for a format, unit, code or convention, the user phrases the value casually and the argument converts it, e.g. "in Berkeley" -> "Berkeley, CA" for "City, State"; "March 3rd 2024" -> "2024-03-03"; "Germany" -> "DE" for an ISO code; "'19" -> 2019; "a couple of" -> 2; "three hours" -> 180 for minutes.
- At least one argument should need such a conversion when the parameters allow it. The conversion must be unambiguous: anyone reading the request and the function description must arrive at exactly the same value (no relative dates such as "next Friday", nothing to guess).
- Names, ids and free text are copied verbatim (fix nothing); keep free-text values short.
""",
}

PARALLEL_PROMPT = """You are creating training data for a function-calling assistant that can make several function calls at once.

Available functions:
{tools}

Write ONE realistic user request that requires exactly {n} function calls, all made together in a single reply:
{call_list}
{shape}
Do not mention function names or parameter names.

Arguments: for each call give values for exactly the listed parameters.
- The request must state (or make unambiguous) every value of every call, and must not provide information for any other parameter.
- Choose concrete, realistic and varied values.
- Write each argument value exactly as the function expects it (right unit, format or enum value); names, ids and free text appear verbatim in the request.
- Nothing in the request should require any call other than these {n}.

Style of the request: {style}.

Return JSON with "calls" first (arguments of call_1 ... call_{n}, in the order above), then "query"."""

PARALLEL_SHAPES = {
    "same": "The user wants the same operation done for {n} different items (e.g. the weather in three cities), so `{name}` is called {n} times with different values.",
    "different": "The user asks for {n} different things in one message; each is served by exactly one of the calls above.",
}

NONE_PROMPT = """You are creating training data for a function-calling assistant. It must call a function only when one of the available functions can actually fulfill the request, and otherwise answer in plain text.

Available functions:
{tools}

Write ONE realistic user message that NONE of the available functions can fulfill: {flavor}
Then write the assistant's reply: plain text, at most two short sentences. {reply_rule} Do not invent results, do not mention function names, and do not write any function call.

Style of the message: {style}.

Return JSON with "query" first, then "response"."""

NONE_FLAVORS = {
    "related": ("it is on the same topic as the functions, so a keyword-matching system might pick one, but it asks for something none of them does (a different action, a different kind of object, or information they do not return). Check every function: none may be able to serve it, even partially.",
                "Say briefly that this is not something you can do with the available tools."),
    "unrelated": ("it asks for a task from a completely different domain than all of the functions.",
                  "Say briefly that this is not something you can do with the available tools."),
    "chat": ("it is small talk, a general-knowledge question, or a request for advice or writing that needs no tool.",
             "Answer it directly and briefly, the way a helpful assistant would."),
}


def _sample_toolset(cfg, rng, fam, families_by_domain, all_families):
    target = rng.choice(fam["functions"])
    n_tools = rng.choices(list(cfg["n_tools_weights"]), weights=list(cfg["n_tools_weights"].values()))[0]
    mode = rng.choices(list(cfg["distractor_mix"]), weights=list(cfg["distractor_mix"].values()))[0]
    tools = pick_toolset(rng, fam, target, int(n_tools), mode, families_by_domain, all_families)
    return target, tools, mode


def pick_toolset(rng, fam, target, n_tools, mode, families_by_domain, all_families):
    """target + (n_tools - 1) distractors: hard = same family (siblings), random = other domains,
    mixed = at least one of each (when n_d >= 2)."""
    siblings = [f for f in fam["functions"] if f["name"] != target["name"]]
    others = [f for g in all_families if g["domain"] != fam["domain"] for f in g["functions"]]
    n_d = n_tools - 1
    if mode == "hard":
        pool = siblings[:]
        rng.shuffle(pool)
        distractors = pool[:n_d]
        if len(distractors) < n_d:  # fill from other families of the same domain
            same = [f for g in families_by_domain[fam["domain"]] if g is not fam for f in g["functions"]]
            distractors += rng.sample(same, min(len(same), n_d - len(distractors)))
    elif mode == "random":
        distractors = rng.sample(others, n_d)
    else:  # mixed: at least one sibling and one unrelated tool (when n_d >= 2)
        n_hard = max(1, n_d // 2) if n_d >= 2 else rng.randint(0, 1)
        distractors = rng.sample(siblings, min(n_hard, len(siblings)))
        distractors += rng.sample(others, n_d - len(distractors))
    tools = [target] + distractors
    rng.shuffle(tools)
    return tools


def _args_schema(fn, keys):
    props = fn["parameters"]["properties"]
    return {"type": "object", "properties": {k: to_jsonschema(props[k]) for k in keys},
            "required": keys, "additionalProperties": False}


def _sample_keys(cfg, rng, fn):
    params = fn["parameters"]
    req = list(params.get("required", []))
    return req + [k for k in params["properties"] if k not in req and rng.random() < cfg["optional_prob"]]


def _keys_text(keys):
    return ", ".join(f"`{k}`" for k in keys) if keys else "(none: the call takes no arguments)"


def _tools_text(tools):
    return "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)


def _job_single(cfg, rng, fam, by_domain, families, style):
    target, tools, mode = _sample_toolset(cfg, rng, fam, by_domain, families)
    keys = _sample_keys(cfg, rng, target)
    vs = cfg.get("value_style_mix", {"verbatim": 1})
    value_style = rng.choices(list(vs), weights=list(vs.values()))[0]
    schema = {"type": "object", "properties": {"arguments": _args_schema(target, keys),
                                               "query": {"type": "string"}},
              "required": ["arguments", "query"]}
    prompt = EXAMPLE_PROMPT.format(tools=_tools_text(tools), target=target["name"],
                                   keys=_keys_text(keys), style=style,
                                   value_rules=VALUE_RULES[value_style])
    return {"kind": "single", "tools": tools, "targets": [target["name"]], "keys": [keys],
            "distractor_type": mode, "value_style": value_style, "prompt": prompt, "schema": schema}


def _job_parallel(cfg, rng, fam, by_domain, families, style):
    shape = "same" if rng.random() < cfg.get("parallel_same_frac", 0.5) else "different"
    n = rng.choice([2, 3]) if shape == "same" else min(rng.choice([2, 2, 3]), len(fam["functions"]))
    picked = [rng.choice(fam["functions"])] * n if shape == "same" else rng.sample(fam["functions"], n)
    uniq = list({f["name"]: f for f in picked}.values())
    mode = rng.choice(["hard", "random"])
    n_tools = len(uniq) + rng.choice([1, 2])
    tools = pick_toolset(rng, fam, uniq[0], n_tools, mode, by_domain, families)
    for f in uniq[1:]:  # make sure every target is present, replacing a distractor
        if f["name"] not in {t["name"] for t in tools}:
            free = [i for i, t in enumerate(tools) if t["name"] not in {u["name"] for u in uniq}]
            if free:
                tools[free[0]] = f
            else:
                tools.append(f)
    keys = [_sample_keys(cfg, rng, f) for f in picked]
    if shape == "same":
        keys = [keys[0]] * n
    call_list = "\n".join(f"call_{i + 1}: `{f['name']}` with parameters {_keys_text(k)}"
                          for i, (f, k) in enumerate(zip(picked, keys)))
    calls_schema = {"type": "object",
                    "properties": {f"call_{i + 1}": _args_schema(f, k) for i, (f, k) in enumerate(zip(picked, keys))},
                    "required": [f"call_{i + 1}" for i in range(n)], "additionalProperties": False}
    schema = {"type": "object", "properties": {"calls": calls_schema, "query": {"type": "string"}},
              "required": ["calls", "query"]}
    prompt = PARALLEL_PROMPT.format(tools=_tools_text(tools), n=n, call_list=call_list,
                                    shape=PARALLEL_SHAPES[shape].format(n=n, name=picked[0]["name"]),
                                    style=style)
    return {"kind": "parallel", "tools": tools, "targets": [f["name"] for f in picked], "keys": keys,
            "distractor_type": mode, "parallel_shape": shape, "prompt": prompt, "schema": schema}


def _job_none(cfg, rng, fam, by_domain, families, style):
    target, tools, mode = _sample_toolset(cfg, rng, fam, by_domain, families)
    nf = cfg.get("none_flavor_mix", {"related": 0.6, "unrelated": 0.2, "chat": 0.2})
    flavor = rng.choices(list(nf), weights=list(nf.values()))[0]
    what, reply_rule = NONE_FLAVORS[flavor]
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "response": {"type": "string"}},
              "required": ["query", "response"]}
    prompt = NONE_PROMPT.format(tools=_tools_text(tools), flavor=what, reply_rule=reply_rule, style=style)
    return {"kind": "none", "tools": tools, "targets": [], "keys": [], "distractor_type": mode,
            "none_flavor": flavor, "prompt": prompt, "schema": schema}


JOB_BUILDERS = {"single": _job_single, "parallel": _job_parallel, "none": _job_none}


def stage_examples(cfg, rng: random.Random, teacher, families, n_examples: int):
    by_domain = {}
    for f in families:
        by_domain.setdefault(f["domain"], []).append(f)
    kinds = cfg.get("kind_mix", {"single": 1})
    jobs = []
    for i in range(n_examples):
        fam = rng.choice(families)
        kind = rng.choices(list(kinds), weights=list(kinds.values()))[0] if len(kinds) > 1 else "single"
        style = rng.choice(REQUEST_STYLES)
        job = JOB_BUILDERS[kind](cfg, rng, fam, by_domain, families, style)
        jobs.append({"id": f"{cfg.get('id_prefix', 'syn')}-{i:06d}", "family_id": fam["family_id"],
                     "domain": fam["domain"], "style": style, **job})
    log(f"examples: generating {len(jobs)} {dict(Counter(j['kind'] for j in jobs))}")
    outs = teacher.generate_json([j["prompt"] for j in jobs], [j["schema"] for j in jobs],
                                 temperature=0.9, max_tokens=1024, seed=cfg["seed"] + 1)
    rows = []
    for j, out in zip(jobs, outs):
        out = out or {}
        row = {"id": j["id"], "source": "synthetic", "domain": j["domain"], "family_id": j["family_id"],
               "tools": j["tools"], "query": out.get("query"), "distractor_type": j["distractor_type"],
               "n_tools": len(j["tools"]), "style": j["style"], "teacher": teacher.model,
               "gen_version": cfg["gen_version"]}
        if j["kind"] == "single":  # same row layout as v1
            row.update(target={"name": j["targets"][0], "arguments": out.get("arguments")},
                       requested_keys=j["keys"][0], value_style=j["value_style"])
            if "kind_mix" in cfg:
                row.update(kind="single", calls=[row["target"]])
        elif j["kind"] == "parallel":
            args = out.get("calls") or {}
            row.update(kind="parallel", parallel_shape=j["parallel_shape"], requested_keys=j["keys"],
                       calls=[{"name": n, "arguments": args.get(f"call_{i + 1}")}
                              for i, n in enumerate(j["targets"])])
        else:
            row.update(kind="none", none_flavor=j["none_flavor"], calls=[], response=out.get("response"))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ stage: verify

def _norm(v):
    if isinstance(v, str):
        return " ".join(v.strip().casefold().split())
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def calls_match(pred: dict, gold: dict) -> bool:
    return pred["name"] == gold["name"] and _norm(pred["arguments"]) == _norm(gold["arguments"])


def calls_match_multi(pred: list[dict], gold: list[dict]) -> bool:
    """Same calls as a multiset (order-free), each compared with calls_match."""
    if len(pred) != len(gold):
        return False
    left = list(pred)
    for g in gold:
        i = next((i for i, p in enumerate(left) if calls_match(p, g)), None)
        if i is None:
            return False
        left.pop(i)
    return True


def static_check(ex) -> str | None:
    """Reason to reject, or None."""
    q, kind = ex["query"], ex.get("kind", "single")
    if not isinstance(q, str):
        return "unparseable"
    if not 10 <= len(q) <= 800:
        return "query_length"
    low = q.lower()
    if any(t["name"].lower() in low for t in ex["tools"]):
        return "names_function"
    if kind == "none":
        r = ex.get("response")
        if not isinstance(r, str) or not 5 <= len(r.strip()) <= 600:
            return "bad_response"
        if "<tool_call>" in r or any(t["name"].lower() in r.lower() for t in ex["tools"]):
            return "names_function"
        return None
    calls = example_calls(ex)
    keys = ex["requested_keys"] if kind == "parallel" else [ex["requested_keys"]]
    for call, k in zip(calls, keys):
        if call["arguments"] is None:
            return "unparseable"
        try:
            validate_call(call, ex["tools"])
        except SchemaError:
            return "schema_invalid"
        if set(call["arguments"]) != set(k):
            return "wrong_keys"
        if any(isinstance(v, str) and not v.strip() for v in call["arguments"].values()):
            return "empty_value"
    if kind == "parallel" and len({json.dumps(_norm(c), sort_keys=True) for c in calls}) < len(calls):
        return "duplicate_calls"
    return None


def stage_verify(cfg, teacher, rows):
    stats = Counter()
    survivors, rejects = [], []
    for ex in rows:
        reason = static_check(ex)
        if reason:
            stats[f"drop_{reason}"] += 1
            rejects.append({**ex, "reject_reason": reason})
        else:
            survivors.append(ex)
    log(f"verify: {len(survivors)}/{len(rows)} pass static checks; blind-solving")
    preds = teacher.solve([e["query"] for e in survivors], [e["tools"] for e in survivors],
                          thinking=cfg.get("verify_thinking", False))
    kept = []
    for ex, pred in zip(survivors, preds):
        kind, gold = ex.get("kind", "single"), example_calls(ex)
        if pred is None:  # request failed / unparseable output
            reason = "solver_failed"
        elif kind == "none":
            reason = "solver_called_tool" if pred else None
        elif not pred:
            reason = "solver_no_call"
        elif len(pred) != len(gold):
            reason = "solver_multi_call" if len(gold) == 1 else "solver_wrong_count"
        elif sorted(p["name"] for p in pred) != sorted(g["name"] for g in gold):
            reason = "solver_wrong_function"
        elif not calls_match_multi(pred, gold):
            reason = "solver_wrong_arguments"
        else:
            reason = None
        if reason is None:
            kept.append(ex)
            continue
        stats[f"drop_{reason}"] += 1
        stats[f"drop_{reason}:{kind}"] += 1
        rejects.append({**ex, "reject_reason": reason, "solver": pred})
    stats["kept"] = len(kept)
    for k, n in Counter(e.get("kind", "single") for e in kept).items():
        stats[f"kept:{k}"] = n
    log(f"verify: kept {len(kept)}/{len(rows)}; {dict(stats)}")
    return kept, dict(stats), rejects


# ------------------------------------------------------------------ stage: build

def name_key(name: str) -> str:
    """Style-insensitive function-name key: flights.get_status == getFlightStatus-ish."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_bfcl(bfcl_dir, categories=("multiple", "live_multiple")):
    queries, names = [], set()
    if categories == "all":
        categories = sorted(p.name[len("BFCL_v4_"):-len(".json")] for p in Path(bfcl_dir).glob("BFCL_v4_*.json"))
    for cat in categories:
        for ex in read_jsonl(Path(bfcl_dir) / f"BFCL_v4_{cat}.json"):
            queries.extend(m["content"] for turn in ex["question"] for m in turn if m["role"] == "user")
            names.update(name_key(f["name"]) for f in ex["function"])
    return queries, names


def stage_build(cfg, rng: random.Random, rows):
    stats = Counter(input=len(rows))
    bfcl_queries, bfcl_names = load_bfcl(cfg["bfcl_dir"],
                                         cfg.get("bfcl_decontam_categories", ("multiple", "live_multiple")))
    bfcl_index = MinHashIndex()
    bfcl_8grams = set()
    for i, q in enumerate(bfcl_queries):
        bfcl_index.add(i, q)
        bfcl_8grams |= word_ngrams(q, 8)

    # v2+: tool names of earlier versions (their val families must stay unseen)
    exclude_names = {name_key(f["name"]) for path in cfg.get("exclude_tools_from", [])
                     for fam in read_jsonl(path) for f in fam["functions"]}
    kept, seen_exact, own_index = [], set(), MinHashIndex()
    for ex in rows:
        nq = normalize(ex["query"])
        if any(name_key(t["name"]) in exclude_names for t in ex["tools"]):
            stats["drop_earlier_version_tool"] += 1
            continue
        if any(name_key(t["name"]) in bfcl_names for t in ex["tools"]):
            stats["drop_bfcl_tool_name"] += 1
            continue
        if word_ngrams(ex["query"], 8) & bfcl_8grams:
            stats["drop_bfcl_8gram"] += 1
            continue
        if bfcl_index.query(ex["query"], cfg["bfcl_sim_threshold"]):
            stats["drop_bfcl_near_dup"] += 1
            continue
        if nq in seen_exact:
            stats["drop_exact_dup"] += 1
            continue
        if own_index.query(ex["query"], cfg["dedup_threshold"]):
            stats["drop_near_dup"] += 1
            continue
        seen_exact.add(nq)
        own_index.add(ex["id"], ex["query"])
        kept.append(ex)

    # family-held-out validation split: val targets come from families never seen in train
    fams = sorted({e["family_id"] for e in kept})
    rng.shuffle(fams)
    val_fams = set(fams[:max(1, math.ceil(cfg["val_family_frac"] * len(fams)))])
    val_tool_names = {c["name"] for e in kept if e["family_id"] in val_fams for c in example_calls(e)}
    train, val = [], []
    for ex in kept:
        if ex["family_id"] in val_fams:
            val.append(ex)
        elif any(t["name"] in val_tool_names for t in ex["tools"]):
            stats["drop_contains_val_tool"] += 1
        else:
            train.append(ex)
    val = val[:cfg["max_val"]]
    stats.update(train=len(train), val=len(val))
    log(f"build: {dict(stats)}")
    return train, val, dict(stats)


def describe(rows):
    return {
        "n": len(rows),
        "domains": dict(Counter(r["domain"] for r in rows).most_common()),
        "distractor_type": dict(Counter(r["distractor_type"] for r in rows)),
        "n_tools": dict(sorted(Counter(r["n_tools"] for r in rows).items())),
        "kind": dict(Counter(r.get("kind", "single") for r in rows)),
        "n_calls": dict(sorted(Counter(len(example_calls(r)) for r in rows).items())),
        "n_arguments": dict(sorted(Counter(len(c["arguments"]) for r in rows for c in example_calls(r)).items())),
        "target_position": dict(sorted(Counter(
            [t["name"] for t in r["tools"]].index(r["target"]["name"])
            for r in rows if r.get("kind", "single") == "single").items())),
        "value_style": dict(Counter(r["value_style"] for r in rows if "value_style" in r)),
        "families": len({r["family_id"] for r in rows}),
    }


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all"] + STAGES)
    ap.add_argument("--n-examples", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.n_examples:
        cfg["n_examples"] = args.n_examples
    out = Path(args.out_dir or cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    stages = STAGES if args.stage == "all" else [args.stage]
    files = {"tools": out / "tools.jsonl", "examples": out / "examples_raw.jsonl",
             "verify": out / "examples_verified.jsonl", "build": out / "train.jsonl"}
    stats_path = out / "stage_stats.json"
    all_stats = json.load(open(stats_path)) if stats_path.exists() else {}

    teachers = {}

    def get_teacher(stage):
        name = cfg["stage_teacher"][stage]
        if name not in teachers:
            spec = cfg["teachers"][name]
            if spec["kind"] == "openrouter":
                from toolsel.data.api_teacher import OpenRouterTeacher
                teachers[name] = OpenRouterTeacher(spec["model"], max_cost_usd=spec["max_cost_usd"],
                                                   concurrency=spec.get("concurrency", 32))
            else:
                from toolsel.data.teacher import Teacher
                teachers[name] = Teacher(spec["model"], max_model_len=spec["max_model_len"],
                                         gpu_memory_utilization=spec["gpu_memory_utilization"],
                                         seed=cfg["seed"], **spec.get("vllm_kwargs", {}))
        return teachers[name]

    for stage in stages:
        if files[stage].exists() and not args.force:
            log(f"{stage}: {files[stage]} exists, skipping")
            continue
        rng = random.Random(f"{cfg['seed']}-{stage}")
        t0 = time.time()
        if stage == "tools":
            families, st, rejects = stage_tools(cfg, rng, get_teacher("tools"))
            write_jsonl(files["tools"], families)
            write_jsonl(out / "rejects_tools.jsonl", rejects)
        elif stage == "examples":
            rows = stage_examples(cfg, rng, get_teacher("examples"), read_jsonl(files["tools"]),
                                  cfg["n_examples"])
            write_jsonl(files["examples"], rows)
            st = {"generated": len(rows)}
        elif stage == "verify":
            kept, st, rejects = stage_verify(cfg, get_teacher("verify"), read_jsonl(files["examples"]))
            write_jsonl(files["verify"], kept)
            write_jsonl(out / "rejects_verify.jsonl", rejects)
        else:
            train, val, st = stage_build(cfg, rng, read_jsonl(files["verify"]))
            write_jsonl(out / "val.jsonl", val)
            write_jsonl(files["build"], train)
            manifest = {"config": cfg, "stage_stats": {**all_stats, "build": st},
                        "train": describe(train), "val": describe(val)}
            json.dump(manifest, open(out / "manifest.json", "w"), indent=2)
        st["seconds"] = round(time.time() - t0, 1)
        if stage in cfg["stage_teacher"] and hasattr(teachers.get(cfg["stage_teacher"][stage]), "stats"):
            st["api"] = teachers[cfg["stage_teacher"][stage]].stats()  # cumulative for that teacher
        all_stats[stage] = st
        json.dump(all_stats, open(stats_path, "w"), indent=2)
    log("done")


if __name__ == "__main__":
    main()
