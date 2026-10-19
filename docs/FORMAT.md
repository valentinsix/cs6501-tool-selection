# Shared data / prompt format (training ⇄ evaluation)

Everything goes through `toolsel/format.py`. Training and the BFCL handler must both use it so
the model sees byte-identical prompts.

## Tools
Tools are **BFCL function docs, unconverted**: `{"name", "description", "parameters": {"type": "dict", "properties", "required"}}`,
with BFCL type names (`string, integer, float, boolean, array, tuple, dict, any`) and dotted names
allowed (`math.factorial`). This is what BFCL passes to local FC models, so no conversion step exists.

## Prompt
`render_prompt(tokenizer, query, tools)` = Qwen3.5's own chat template with `tools=tools`,
`add_generation_prompt=True`, `enable_thinking=False`. No system prompt unless the BFCL entry has
one. The prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`.

## Output
Qwen3.5's native XML tool call (the model's pretrained format):

```
<tool_call>
<function=get_weather>
<parameter=city>
Boston
</parameter>
</function>
</tool_call><|im_end|>
```

`parse_tool_calls(text, tools)` → `[{"name", "arguments"}]`, casting each parameter string with the
tool schema (int/float/bool, JSON or Python literal for arrays/dicts). `to_bfcl(calls)` → BFCL's
`decode_ast` format `[{name: arguments}]`. Raises `ParseError` when there is no tool call.

Verified: all 1,234 BFCL Multiple + Live Multiple ground-truth answers whose labels match their own
schema round-trip render → parse unchanged (`tests/test_format.py`; 19 BFCL labels contradict
their schema, e.g. `true` for a string-typed enum, and are skipped).

## Training record (`train.jsonl`, `val.jsonl`)
```json
{"id": "syn-000123", "source": "synthetic", "domain": "travel", "family_id": "travel/0007",
 "tools": [ ...2-4 BFCL-style docs, shuffled... ],
 "query": "user request",
 "target": {"name": "flights.search", "arguments": {"origin": "BOS"}},
 "requested_keys": ["origin"], "distractor_type": "hard|mixed|random", "n_tools": 3,
 "style": "...", "teacher": "Qwen/Qwen3.5-9B", "gen_version": "v1"}
```

Argument convention (matches BFCL's AST checker): the gold call contains the required arguments
plus only the optional ones the user actually specified, never defaults the user did not state.

## BFCL handler (for evaluation)
BFCL has no Qwen3.5 handler. A handler only needs:
- `_format_prompt(messages, function)` → `tokenizer.apply_chat_template(messages, tools=function, add_generation_prompt=True, tokenize=False, enable_thinking=False)`
- `decode_ast(result, ...)` → `to_bfcl(parse_tool_calls(result, functions))`

## Checkpoints
Private HF repo; one branch/folder per run with `adapter/` (LoRA), `merged/` (full weights, load
directly in vLLM), `config.json`, `train_metrics.json`, `train_log.csv`, and the data `manifest.json`.
