"""Tool schemas in BFCL ("gorilla") format and validation of calls against them.

A tool looks exactly like a BFCL function doc:

    {"name": "flights.search",
     "description": "...",
     "parameters": {"type": "dict",
                    "properties": {"origin": {"type": "string", "description": "..."}, ...},
                    "required": ["origin"]}}

We keep BFCL's own type names (dict, float, tuple, any, ...) and allow dotted names,
because BFCL's local FC handlers pass function docs to the model unconverted.
"""

from __future__ import annotations

import re
from typing import Any

SCALAR_TYPES = {"string", "integer", "float", "number", "boolean"}
CONTAINER_TYPES = {"array", "tuple", "dict", "object"}
ALL_TYPES = SCALAR_TYPES | CONTAINER_TYPES | {"any"}

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")


class SchemaError(ValueError):
    pass


def tool_index(tools: list[dict]) -> dict[str, dict]:
    return {t["name"]: t for t in tools}


def _check_param(path: str, spec: Any, strict: bool, top: bool = False) -> None:
    if not isinstance(spec, dict):
        raise SchemaError(f"{path}: spec must be an object")
    t = spec.get("type")
    if strict and t not in ALL_TYPES:
        raise SchemaError(f"{path}: unknown type {t!r}")
    if strict and top and not isinstance(spec.get("description"), str):
        raise SchemaError(f"{path}: description must be a string")
    if strict and "enum" in spec:
        enum = spec["enum"]
        if not isinstance(enum, list) or not enum:
            raise SchemaError(f"{path}: enum must be a non-empty list")
        for v in enum if t in SCALAR_TYPES else []:  # on arrays, enum constrains items
            if not value_matches(v, {"type": t}):
                raise SchemaError(f"{path}: enum value {v!r} does not match type {t}")
    if t in ("array", "tuple") and "items" in spec:
        _check_param(f"{path}.items", spec["items"], strict)
    if t in ("dict", "object") and "properties" in spec:
        for k, sub in spec["properties"].items():
            _check_param(f"{path}.{k}", sub, strict)


def validate_tool(tool: Any, strict: bool = True) -> None:
    """Raise SchemaError if `tool` is not a well-formed BFCL-style function doc.

    strict=True is for tools we generate (known types, typed enums, descriptions);
    strict=False only checks structure, since BFCL's own docs are looser than that.
    """
    if not isinstance(tool, dict):
        raise SchemaError("tool must be an object")
    name = tool.get("name")
    if not isinstance(name, str) or (strict and not NAME_RE.match(name)):
        raise SchemaError(f"bad tool name {name!r}")
    if strict and (not isinstance(tool.get("description"), str) or not tool["description"].strip()):
        raise SchemaError(f"{name}: missing description")
    params = tool.get("parameters")
    if not isinstance(params, dict) or params.get("type") != "dict":
        raise SchemaError(f"{name}: parameters must have type 'dict'")
    props = params.get("properties")
    if not isinstance(props, dict):
        raise SchemaError(f"{name}: parameters.properties must be an object")
    for k, spec in props.items():
        if strict and not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise SchemaError(f"{name}: bad parameter name {k!r}")
        _check_param(f"{name}.{k}", spec, strict, top=True)
    req = params.get("required", [])
    if not isinstance(req, list) or any(r not in props for r in req):
        raise SchemaError(f"{name}: required must list existing properties")


def value_matches(value: Any, spec: dict) -> bool:
    """Whether `value` has the type declared by `spec` (BFCL type names)."""
    t = spec.get("type", "any")
    if t == "any":
        return True
    if t == "string":
        ok = isinstance(value, str)
    elif t == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif t in ("float", "number"):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif t == "boolean":
        ok = isinstance(value, bool)
    elif t in ("array", "tuple"):
        ok = isinstance(value, list) and all(
            value_matches(v, spec["items"]) for v in value
        ) if "items" in spec else isinstance(value, list)
    elif t in ("dict", "object"):
        ok = isinstance(value, dict)
    else:
        ok = False
    if ok and "enum" in spec and t not in CONTAINER_TYPES:
        ok = value in spec["enum"]
    return ok


def validate_call(call: dict, tools: list[dict]) -> None:
    """Raise SchemaError unless `call` = {"name", "arguments"} is valid for `tools`."""
    idx = tool_index(tools)
    name = call.get("name")
    if name not in idx:
        raise SchemaError(f"unknown function {name!r}")
    args = call.get("arguments")
    if not isinstance(args, dict):
        raise SchemaError("arguments must be an object")
    params = idx[name]["parameters"]
    props = params["properties"]
    for k, v in args.items():
        if k not in props:
            raise SchemaError(f"{name}: unknown argument {k!r}")
        if not value_matches(v, props[k]):
            raise SchemaError(f"{name}: argument {k}={v!r} does not match {props[k].get('type')}")
    missing = [r for r in params.get("required", []) if r not in args]
    if missing:
        raise SchemaError(f"{name}: missing required arguments {missing}")
