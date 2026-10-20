"""Synthetic tool-selection data pipeline.

Stages (each writes a file in out_dir and is skipped if that file exists, unless --force):
  tools     teacher designs families of related functions per domain/service -> tools.jsonl
  examples  sample candidate sets (hard / random distractors); teacher writes the request
            and gold arguments under a per-example JSON schema    -> examples_raw.jsonl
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

Return JSON: {{"service": <product name>, "functions": [...]}}."""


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
    jobs = []
    styles = list(NAMING_STYLES)
    for domain, services in DOMAINS.items():
        for service in services:
            for v in range(cfg["families_per_service"]):
                k = rng.randint(3, 6)
                style = rng.choice(styles)
                jobs.append({"domain": domain, "service": service, "variant": v + 1, "k": k,
                             "naming_style": style})
    prompts = [FAMILY_PROMPT.format(domain=j["domain"], service=j["service"], variant=j["variant"],
                                    k=j["k"], naming=NAMING_STYLES[j["naming_style"]]) for j in jobs]
    log(f"tools: generating {len(jobs)} families")
    outs = teacher.generate_json(prompts, FAMILY_JS, temperature=1.0, max_tokens=3072,
                                 seed=cfg["seed"])
    families, seen_names, stats, rejects = [], set(), Counter(), []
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
            if not 1 <= n_params <= 8 or fn["name"] in seen_names:
                stats["function_rejected"] += 1
                rejects.append({"reason": "n_params" if fn["name"] not in seen_names else "duplicate_name",
                                "function": fn})
                continue
            seen_names.add(fn["name"])
            funcs.append(fn)
        if len(funcs) < 3:
            stats["family_too_small"] += 1
            continue
        stats["functions"] += len(funcs)
        families.append({"family_id": f"{j['domain']}/{len(families):04d}", "domain": j["domain"],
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
- Write each argument value exactly as the function expects it (right unit, format or enum value). If a value needs a specific format (a date, a code, an id), the user should state it explicitly so that it maps to the argument without guessing.
- String values (names, ids, codes, free text) must appear verbatim in the request; keep free-text values short. Only enum values and formatted values (dates, units) may be phrased differently.
- Do not mention anything that would suggest a value for a parameter that is not in the list above (e.g. do not ask for "the episode list" if `include_episodes` is not listed).

Style of the request: {style}.

Return JSON with "arguments" first, then "query"."""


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


def stage_examples(cfg, rng: random.Random, teacher, families, n_examples: int):
    by_domain = {}
    for f in families:
        by_domain.setdefault(f["domain"], []).append(f)
    jobs = []
    for i in range(n_examples):
        fam = rng.choice(families)
        target, tools, mode = _sample_toolset(cfg, rng, fam, by_domain, families)
        params = target["parameters"]
        req = list(params.get("required", []))
        opt = [k for k in params["properties"] if k not in req and rng.random() < cfg["optional_prob"]]
        keys = req + opt
        style = rng.choice(REQUEST_STYLES)
        schema = {
            "type": "object",
            "properties": {
                "arguments": {"type": "object",
                              "properties": {k: to_jsonschema(params["properties"][k]) for k in keys},
                              "required": keys, "additionalProperties": False},
                "query": {"type": "string"},
            },
            "required": ["arguments", "query"],
        }
        prompt = EXAMPLE_PROMPT.format(
            tools="\n".join(json.dumps(t, ensure_ascii=False) for t in tools), target=target["name"],
            keys=", ".join(f"`{k}`" for k in keys) if keys else "(none: the call takes no arguments)",
            style=style)
        jobs.append({"id": f"syn-{i:06d}", "family_id": fam["family_id"], "domain": fam["domain"],
                     "tools": tools, "target_name": target["name"], "keys": keys,
                     "distractor_type": mode, "style": style, "prompt": prompt, "schema": schema})
    log(f"examples: generating {len(jobs)}")
    outs = teacher.generate_json([j["prompt"] for j in jobs], [j["schema"] for j in jobs],
                                 temperature=0.9, max_tokens=1024, seed=cfg["seed"] + 1)
    rows = []
    for j, out in zip(jobs, outs):
        rows.append({
            "id": j["id"], "source": "synthetic", "domain": j["domain"], "family_id": j["family_id"],
            "tools": j["tools"],
            "query": (out or {}).get("query"),
            "target": {"name": j["target_name"], "arguments": (out or {}).get("arguments")},
            "requested_keys": j["keys"], "distractor_type": j["distractor_type"],
            "n_tools": len(j["tools"]), "style": j["style"], "teacher": teacher.model,
            "gen_version": cfg["gen_version"],
        })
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


def static_check(ex) -> str | None:
    """Reason to reject, or None."""
    q, call = ex["query"], ex["target"]
    if not isinstance(q, str) or call["arguments"] is None:
        return "unparseable"
    if not 10 <= len(q) <= 800:
        return "query_length"
    try:
        validate_call(call, ex["tools"])
    except SchemaError:
        return "schema_invalid"
    if set(call["arguments"]) != set(ex["requested_keys"]):
        return "wrong_keys"
    if any(isinstance(v, str) and not v.strip() for v in call["arguments"].values()):
        return "empty_value"
    low = q.lower()
    if any(t["name"].lower() in low for t in ex["tools"]):
        return "names_function"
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
        if not pred:
            reason = "solver_no_call"
        elif len(pred) != 1:
            reason = "solver_multi_call"
        elif pred[0]["name"] != ex["target"]["name"]:
            reason = "solver_wrong_function"
        elif not calls_match(pred[0], ex["target"]):
            reason = "solver_wrong_arguments"
        else:
            kept.append(ex)
            continue
        stats[f"drop_{reason}"] += 1
        rejects.append({**ex, "reject_reason": reason, "solver": pred})
    stats["kept"] = len(kept)
    log(f"verify: kept {len(kept)}/{len(rows)}; {dict(stats)}")
    return kept, dict(stats), rejects


# ------------------------------------------------------------------ stage: build

def name_key(name: str) -> str:
    """Style-insensitive function-name key: flights.get_status == getFlightStatus-ish."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_bfcl(bfcl_dir):
    queries, names = [], set()
    for cat in ["multiple", "live_multiple"]:
        for ex in read_jsonl(Path(bfcl_dir) / f"BFCL_v4_{cat}.json"):
            queries.extend(m["content"] for turn in ex["question"] for m in turn if m["role"] == "user")
            names.update(name_key(f["name"]) for f in ex["function"])
    return queries, names


def stage_build(cfg, rng: random.Random, rows):
    stats = Counter(input=len(rows))
    bfcl_queries, bfcl_names = load_bfcl(cfg["bfcl_dir"])
    bfcl_index = MinHashIndex()
    bfcl_8grams = set()
    for i, q in enumerate(bfcl_queries):
        bfcl_index.add(i, q)
        bfcl_8grams |= word_ngrams(q, 8)

    kept, seen_exact, own_index = [], set(), MinHashIndex()
    for ex in rows:
        nq = normalize(ex["query"])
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
    val_tool_names = {e["target"]["name"] for e in kept if e["family_id"] in val_fams}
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
        "n_arguments": dict(sorted(Counter(len(r["target"]["arguments"]) for r in rows).items())),
        "target_position": dict(sorted(Counter(
            [t["name"] for t in r["tools"]].index(r["target"]["name"]) for r in rows).items())),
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
