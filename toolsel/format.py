"""Shared prompt/output format, used by BOTH training and evaluation.

Prompt: Qwen3.5's own chat template, applied with `tools=<BFCL function docs, unconverted>`
and thinking disabled (the template then ends the prompt with an empty think block).

Target: the template's native tool-call rendering, e.g.

    <tool_call>
    <function=get_weather>
    <parameter=city>
    Boston
    </parameter>
    </function>
    </tool_call><|im_end|>

`parse_tool_calls` turns model output back into [{"name", "arguments"}], casting the
string-valued parameters with the tool schema; `to_bfcl` gives BFCL's AST-checker format.
See docs/FORMAT.md.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from toolsel.schema import tool_index

END_OF_TURN = "<|im_end|>"


# ---------------------------------------------------------------- rendering

def build_messages(query: str, system: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": query})
    return msgs


def call_to_message(call) -> dict:
    """Assistant turn for one call (dict), several calls (list), or none ([]: use response_message)."""
    calls = [call] if isinstance(call, dict) else call
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls
        ],
    }


def render_prompt(tokenizer, query: str, tools: list[dict], system: str | None = None) -> str:
    return tokenizer.apply_chat_template(
        build_messages(query, system),
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def render_example(tokenizer, query: str, tools: list[dict], call, system: str | None = None,
                   response: str | None = None) -> tuple[str, str]:
    """(prompt, completion) for SFT; completion ends with <|im_end|>.

    call: one call {"name", "arguments"}, a list of calls (parallel), or [] / None together with
    `response`, a plain-text reply (no suitable tool)."""
    prompt = render_prompt(tokenizer, query, tools, system)
    if call:
        answer = call_to_message(call)
    else:
        if not response:
            raise ValueError("an example without calls needs a text response")
        answer = {"role": "assistant", "content": response}
    full = tokenizer.apply_chat_template(
        build_messages(query, system) + [answer],
        tools=tools,
        tokenize=False,
        enable_thinking=False,
    )
    if not full.startswith(prompt):
        raise RuntimeError("chat template: prompt is not a prefix of the full conversation")
    completion = full[len(prompt):].rstrip("\n")
    assert completion.endswith(END_OF_TURN), completion[-50:]
    return prompt, completion


# ---------------------------------------------------------------- parsing

class ParseError(ValueError):
    pass


_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_FUNCTION_RE = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.S)


def _loads(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return raw


def cast_value(raw: str, spec: dict | None) -> Any:
    """Cast a <parameter> string to the declared BFCL type (best effort)."""
    t = (spec or {}).get("type")
    if t == "string":
        return raw
    if t == "integer":
        try:
            return int(raw)
        except ValueError:
            try:
                f = float(raw)
                return int(f) if f.is_integer() else f
            except ValueError:
                return raw
    if t in ("float", "number"):
        try:
            return float(raw)
        except ValueError:
            return raw
    if t == "boolean":
        low = raw.strip().lower()
        return {"true": True, "false": False}.get(low, raw)
    # containers, "any", or unknown parameter: try JSON / Python literal
    return _loads(raw)


def parse_tool_calls(text: str, tools: list[dict] | None = None) -> list[dict]:
    """Parse model output into [{"name", "arguments"}]. Raises ParseError if none found."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = _TOOL_CALL_RE.findall(text)
    if not blocks:
        raise ParseError("no <tool_call> block")
    idx = tool_index(tools) if tools else {}
    calls = []
    for block in blocks:
        m = _FUNCTION_RE.search(block)
        if not m:
            raise ParseError("tool_call without <function=...>")
        name = m.group(1).strip()
        props = idx.get(name, {}).get("parameters", {}).get("properties", {})
        args = {}
        for key, raw in _PARAM_RE.findall(m.group(2)):
            key = key.strip()
            # the template writes "\n<value>\n" inside each parameter tag
            if raw.startswith("\n"):
                raw = raw[1:]
            if raw.endswith("\n"):
                raw = raw[:-1]
            args[key] = cast_value(raw, props.get(key))
        calls.append({"name": name, "arguments": args})
    return calls


def to_bfcl(calls: list[dict]) -> list[dict]:
    """[{"name", "arguments"}] -> BFCL decode_ast format [{name: arguments}]."""
    return [{c["name"]: c["arguments"]} for c in calls]
