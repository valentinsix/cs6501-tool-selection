import json

import pytest

from toolsel.data.xlam import (
    ConversionError, _select_nested, convert_row, convert_tool, convert_type, sample_stratum
)


def test_convert_nested_types():
    assert convert_type("str, optional") == {"type": "string"}
    assert convert_type("List[List[int]]") == {
        "type": "array", "items": {"type": "array", "items": {"type": "integer"}}
    }
    assert convert_type("List[Union[int, float]]") == {
        "type": "array", "items": {"type": "float"}
    }


def test_callable_is_rejected():
    with pytest.raises(ConversionError):
        convert_type("Callable[[float], float]")


def test_convert_row():
    raw = {
        "id": "1", "query": "Weather for Boston",
        "tools": json.dumps([{
            "name": "get_weather", "description": "Get weather.",
            "parameters": {
                "city": {"type": "str", "description": "City"},
                "days": {"type": "int, optional", "description": "Days"},
            },
        }]),
        "answers": json.dumps([{"name": "get_weather", "arguments": {"city": "Boston"}}]),
    }
    row = convert_row(raw)
    assert row["kind"] == "single"
    assert row["target"] == row["calls"][0]
    assert row["tools"][0]["parameters"]["required"] == ["city"]



def test_invalid_default_is_removed():
    tool = convert_tool({
        "name": "predict", "description": "Predict.",
        "parameters": {
            "years": {"type": "int", "description": "Years", "default": "Darwin"},
            "model": {"type": "str, optional", "description": "Model", "default": "Darwin"},
        },
    })
    props = tool["parameters"]["properties"]
    assert "default" not in props["years"]
    assert props["model"]["default"] == "Darwin"


def test_duplicate_tool_names_are_rejected():
    tool = {"name": "search", "description": "Search.", "parameters": {}}
    raw = {"id": "2", "query": "Search for cats",
           "tools": json.dumps([tool, tool]),
           "answers": json.dumps([{"name": "search", "arguments": {}}])}
    with pytest.raises(ConversionError, match="duplicate tool name"):
        convert_row(raw)


def test_balanced_subsets_are_nested():
    specs = [("single_multi_tool", 60), ("single_one_tool", 10),
             ("parallel_multiple", 20), ("parallel_same", 10)]
    rows = []
    for stratum, n in specs:
        for i in range(n):
            kind = "single" if stratum.startswith("single_") else stratum
            n_tools = 1 if stratum == "single_one_tool" else 2
            rows.append({"id": f"{stratum}-{i}", "kind": kind, "n_tools": n_tools})
    subsets = _select_nested(rows, [50, 100], 6501)
    assert {row["id"] for row in subsets[50]} <= {row["id"] for row in subsets[100]}
    assert {s: sum(sample_stratum(row) == s for row in subsets[100]) for s, _ in specs} == {
        "single_multi_tool": 60, "single_one_tool": 10,
        "parallel_multiple": 20, "parallel_same": 10,
    }
