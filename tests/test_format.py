import json
import os
from pathlib import Path

import pytest

from toolsel.format import parse_tool_calls, render_example, render_prompt, to_bfcl
from toolsel.schema import SchemaError, validate_call, validate_tool

TOOLS = [
    {
        "name": "flights.search",
        "description": "Search for flights between two airports.",
        "parameters": {
            "type": "dict",
            "properties": {
                "origin": {"type": "string", "description": "IATA code"},
                "destination": {"type": "string", "description": "IATA code"},
                "passengers": {"type": "integer", "description": "Number of passengers"},
                "max_price": {"type": "float", "description": "Max price in USD"},
                "nonstop": {"type": "boolean", "description": "Only nonstop flights"},
                "cabins": {"type": "array", "items": {"type": "string"}, "description": "Cabins"},
                "filters": {"type": "dict", "description": "Extra filters",
                            "properties": {"airline": {"type": "string", "description": "x"}}},
            },
            "required": ["origin", "destination"],
        },
    },
    {
        "name": "flights.book",
        "description": "Book a flight by id.",
        "parameters": {
            "type": "dict",
            "properties": {"flight_id": {"type": "string", "description": "Flight id"}},
            "required": ["flight_id"],
        },
    },
]

CALL = {
    "name": "flights.search",
    "arguments": {
        "origin": "BOS", "destination": "SFO", "passengers": 2, "max_price": 350.5,
        "nonstop": True, "cabins": ["economy", "premium"], "filters": {"airline": "Delta"},
    },
}


def test_validate():
    for t in TOOLS:
        validate_tool(t)
    validate_call(CALL, TOOLS)
    with pytest.raises(SchemaError):
        validate_call({"name": "flights.search", "arguments": {"origin": "BOS"}}, TOOLS)
    with pytest.raises(SchemaError):
        validate_call({"name": "flights.book", "arguments": {"flight_id": 3}}, TOOLS)
    with pytest.raises(SchemaError):
        validate_call({"name": "nope", "arguments": {}}, TOOLS)


def test_parse_handwritten():
    text = ("<tool_call>\n<function=flights.search>\n<parameter=origin>\nBOS\n</parameter>\n"
            "<parameter=passengers>\n2\n</parameter>\n<parameter=nonstop>\nTrue\n</parameter>\n"
            "<parameter=cabins>\n[\"economy\"]\n</parameter>\n</function>\n</tool_call>")
    calls = parse_tool_calls(text, TOOLS)
    assert calls == [{"name": "flights.search", "arguments": {
        "origin": "BOS", "passengers": 2, "nonstop": True, "cabins": ["economy"]}}]
    assert to_bfcl(calls) == [{"flights.search": calls[0]["arguments"]}]


tokenizer_available = pytest.mark.skipif(
    os.environ.get("TOOLSEL_SKIP_TOKENIZER") == "1", reason="tokenizer tests disabled")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(
        os.environ.get("TOOLSEL_MODEL", "Qwen/Qwen3.5-0.8B"))


@tokenizer_available
def test_roundtrip_through_chat_template(tok):
    prompt, completion = render_example(tok, "Find 2 seats BOS to SFO", TOOLS, CALL)
    assert prompt == render_prompt(tok, "Find 2 seats BOS to SFO", TOOLS)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert json.dumps(TOOLS[0]) in prompt  # tools rendered unconverted, BFCL format
    assert completion.startswith("<tool_call>") and completion.endswith("<|im_end|>")
    assert parse_tool_calls(completion, TOOLS) == [CALL]


@tokenizer_available
def test_parallel_and_text_answers(tok):
    second = {"name": "flights.book", "arguments": {"flight_id": "UA12"}}
    prompt, completion = render_example(tok, "search and book", TOOLS, [CALL, second])
    assert completion.count("<tool_call>") == 2
    assert parse_tool_calls(completion, TOOLS) == [CALL, second]
    reply = "I can only search and book flights, so I can't check the weather."
    prompt2, completion2 = render_example(tok, "weather?", TOOLS, [], response=reply)
    assert prompt2 == render_prompt(tok, "weather?", TOOLS)
    assert completion2 == reply + "<|im_end|>"
    with pytest.raises(ValueError):
        render_example(tok, "weather?", TOOLS, [])


BFCL_DIR = Path(os.environ.get("BFCL_DATA", "data/bfcl"))


@pytest.mark.skipif(not (BFCL_DIR / "BFCL_v4_multiple.json").exists(), reason="no BFCL data")
@tokenizer_available
def test_bfcl_ground_truth_roundtrip(tok):
    """Every BFCL Multiple / Live Multiple tool validates, and rendering then parsing
    the first allowed ground-truth answer gives it back."""
    n, bad_labels = 0, []
    for cat in ["multiple", "live_multiple"]:
        q = [json.loads(l) for l in open(BFCL_DIR / f"BFCL_v4_{cat}.json")]
        a = {d["id"]: d for d in map(json.loads, open(BFCL_DIR / "possible_answer" / f"BFCL_v4_{cat}.json"))}
        for ex in q:
            for t in ex["function"]:
                validate_tool(t, strict=False)
            (name, allowed), = a[ex["id"]]["ground_truth"][0].items()
            args = {k: v[0] for k, v in allowed.items() if v and v[0] != ""}
            call = {"name": name, "arguments": args}
            try:
                validate_call(call, ex["function"])
            except SchemaError:
                bad_labels.append(ex["id"])  # BFCL label inconsistent with its own schema
                continue
            _, completion = render_example(tok, ex["question"][0][-1]["content"], ex["function"], call)
            assert parse_tool_calls(completion, ex["function"]) == [call], ex["id"]
            n += 1
    print(f"roundtrip ok on {n}; skipped {len(bad_labels)} inconsistent labels: {bad_labels[:10]}")
    assert n > 1000


def test_openai_tool_conversion():
    from toolsel.data.api_teacher import to_openai_tools
    api, back = to_openai_tools(TOOLS)
    f = api[0]["function"]
    assert f["name"] == "flights_search" and back["flights_search"] == "flights.search"
    assert f["parameters"]["type"] == "object"
    assert f["parameters"]["properties"]["max_price"]["type"] == "number"
    assert f["parameters"]["properties"]["filters"]["type"] == "object"
    assert TOOLS[0]["parameters"]["type"] == "dict"  # original untouched
