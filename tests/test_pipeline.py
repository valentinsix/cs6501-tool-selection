"""Offline test of the data pipeline with a fake teacher (no GPU / vLLM)."""

import random
from pathlib import Path

import pytest

from toolsel.data import pipeline as P


def _fn(name, params, required):
    return {"name": name, "description": f"Does {name}.",
            "parameters": {"type": "dict",
                           "properties": {k: {"type": t, "description": k} for k, t in params.items()},
                           "required": required}}


def _families():
    fams = []
    for d, domain in enumerate(["travel", "weather", "finance"]):
        for v in range(3):
            fams.append({"family_id": f"{domain}/{d * 3 + v:04d}", "domain": domain, "service": "s",
                         "product": "p", "naming_style": "snake_case",
                         "functions": [_fn(f"{domain}_{v}_{verb}", {"city": "string", "count": "integer"},
                                           ["city"]) for verb in ["search", "book", "cancel", "status"]]})
    return fams


class FakeTeacher:
    model = "fake"

    def generate_json(self, prompts, schemas, **kw):
        out = []
        for i, s in enumerate(schemas):
            keys = s["properties"]["arguments"]["required"]
            args = {k: ("Paris" if k == "city" else 3) for k in keys}
            out.append({"arguments": args, "query": f"request number {i} about Paris with {len(keys)} values"})
        return out

    def solve(self, queries, toolsets, thinking=False):
        return [None] * len(queries)  # replaced per test


CFG = dict(seed=0, gen_version="test", n_tools_weights={2: 1, 3: 1, 4: 1},
           distractor_mix={"hard": 1, "mixed": 1, "random": 1}, optional_prob=0.5,
           bfcl_dir=str(Path(__file__).parent.parent / "data/bfcl"), bfcl_sim_threshold=0.5,
           dedup_threshold=0.8, val_family_frac=0.2, max_val=1000)


def test_examples_verify_build():
    fams = _families()
    rows = P.stage_examples(CFG, random.Random(0), FakeTeacher(), fams, 200)
    assert len(rows) == 200
    for r in rows:
        names = [t["name"] for t in r["tools"]]
        assert r["target"]["name"] in names and 2 <= len(names) <= 4 and len(set(names)) == len(names)
        if r["distractor_type"] == "hard":
            fam = r["family_id"].split("/")[0]
            assert all(n.startswith(fam) for n in names)
        assert P.static_check(r) is None, P.static_check(r)

    teacher = FakeTeacher()
    # solver gets the first half right, picks a wrong function on the second half
    def solve(queries, toolsets, thinking=False):
        res = []
        for i, (q, tools) in enumerate(zip(queries, toolsets)):
            gold = rows[i]["target"]
            if i < 100:
                res.append([gold])
            else:
                other = next(t["name"] for t in tools if t["name"] != gold["name"])
                res.append([{"name": other, "arguments": gold["arguments"]}])
        return res
    teacher.solve = solve
    kept, st, rejects = P.stage_verify(CFG, teacher, rows)
    assert len(kept) == 100 and st["drop_solver_wrong_function"] == 100 and len(rejects) == 100

    if not Path(CFG["bfcl_dir"], "BFCL_v4_multiple.json").exists():
        pytest.skip("no BFCL data")
    train, val, st = P.stage_build(CFG, random.Random(0), kept)
    val_fams = {e["family_id"] for e in val}
    assert val and train and not val_fams & {e["family_id"] for e in train}
    val_tools = {e["target"]["name"] for e in val}
    assert not any(t["name"] in val_tools for e in train for t in e["tools"])
    m = P.describe(train)
    assert sum(m["n_tools"].values()) == len(train)


def test_static_check_rejects():
    fams = _families()
    tools = fams[0]["functions"][:3]
    base = {"tools": tools, "query": "find hotels in Paris please", "requested_keys": ["city"],
            "target": {"name": tools[0]["name"], "arguments": {"city": "Paris"}}}
    assert P.static_check(base) is None
    assert P.static_check({**base, "query": f"call {tools[1]['name']} for Paris"}) == "names_function"
    assert P.static_check({**base, "requested_keys": ["city", "count"]}) == "wrong_keys"
    assert P.static_check({**base, "target": {"name": tools[0]["name"], "arguments": {"count": 2}}}) == "schema_invalid"


def test_decontam_drops_bfcl_question():
    import json
    q = json.loads(open(Path(CFG["bfcl_dir"]) / "BFCL_v4_multiple.json").readline())["question"][0][0]["content"]
    fams = _families()
    tools = fams[0]["functions"][:2]
    ex = {"id": "x", "family_id": fams[0]["family_id"], "domain": "travel", "tools": tools, "query": q,
          "target": {"name": tools[0]["name"], "arguments": {"city": "Paris"}},
          "distractor_type": "hard", "n_tools": 2}
    _, _, st = P.stage_build({**CFG, "val_family_frac": 0.0}, random.Random(0), [ex])
    assert st.get("drop_bfcl_8gram") == 1


def test_sanitize_parameters():
    params = {"type": "dict", "required": ["a", "zz"], "properties": {
        "a": {"type": "string", "description": "a", "enum": [], "items": {"type": "string"}},
        "b": {"type": "boolean", "description": "b", "enum": ["true", "false"]},
        "c": {"type": "array", "description": "c", "items": {"type": "string"}, "enum": []},
        "d": {"type": "string", "description": "d", "enum": ["x", "y"]}}}
    out = P.sanitize_parameters(params)
    assert out["required"] == ["a"]
    assert "enum" not in out["properties"]["a"] and "items" not in out["properties"]["a"]
    assert "enum" not in out["properties"]["b"] and out["properties"]["c"]["items"]
    assert out["properties"]["d"]["enum"] == ["x", "y"]
    P.validate_tool({"name": "f", "description": "f", "parameters": out})


class FakeTeacherV2(FakeTeacher):
    def generate_json(self, prompts, schemas, **kw):
        out = []
        for i, s in enumerate(schemas):
            props = s["properties"]
            q = f"request number {i} about Paris"
            if "response" in props:
                out.append({"query": q, "response": "Sorry, I can't do that with the tools I have."})
            elif "calls" in props:
                calls = {c: {k: (f"City{j}" if k == "city" else j + 1) for k in spec["required"]}
                         for j, (c, spec) in enumerate(props["calls"]["properties"].items())}
                out.append({"calls": calls, "query": q})
            else:
                keys = props["arguments"]["required"]
                out.append({"arguments": {k: ("Paris" if k == "city" else 3) for k in keys}, "query": q})
        return out


def test_v2_kinds_examples_and_verify():
    cfg = {**CFG, "kind_mix": {"single": 1, "parallel": 1, "none": 1},
           "value_style_mix": {"verbatim": 1, "normalize": 1}}
    rows = P.stage_examples(cfg, random.Random(0), FakeTeacherV2(), _families(), 300)
    kinds = {r["kind"] for r in rows}
    assert kinds == {"single", "parallel", "none"}
    for r in rows:
        names = {t["name"] for t in r["tools"]}
        assert all(c["name"] in names for c in P.example_calls(r))
        assert P.static_check(r) is None, (P.static_check(r), r)
        if r["kind"] == "parallel":
            assert len(r["calls"]) in (2, 3) and len(r["tools"]) > len({c["name"] for c in r["calls"]})
        if r["kind"] == "none":
            assert r["calls"] == [] and r["response"]
    assert {r["value_style"] for r in rows if r["kind"] == "single"} == {"verbatim", "normalize"}

    teacher = FakeTeacherV2()
    # perfect solver except: it calls a tool on every other "none" example, and reverses parallel order
    def solve(queries, toolsets, thinking=False):
        res = []
        for i, r in enumerate(rows):
            if r["kind"] == "none":
                res.append([{"name": r["tools"][0]["name"], "arguments": {}}] if i % 2 else [])
            else:
                res.append(list(reversed(P.example_calls(r))))
        return res
    teacher.solve = solve
    kept, st, _ = P.stage_verify(cfg, teacher, rows)
    n_none = sum(r["kind"] == "none" for r in rows)
    assert st["drop_solver_called_tool"] == sum(1 for i, r in enumerate(rows) if r["kind"] == "none" and i % 2)
    assert len(kept) == len(rows) - st["drop_solver_called_tool"] and st["kept:none"] < n_none


def test_calls_match_multi():
    a = {"name": "f", "arguments": {"x": "A"}}
    b = {"name": "f", "arguments": {"x": "b"}}
    assert P.calls_match_multi([b, a], [a, b])
    assert not P.calls_match_multi([a, a], [a, b])
    assert not P.calls_match_multi([a], [a, b])
