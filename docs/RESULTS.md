# Results log

## v1-r16-e3 — first LoRA model (Phase 1)

- Checkpoint: HF `valentinsix/toolsel-qwen3.5-0.8b`, folder `v1-r16-e3/` (`adapter/` = LoRA,
  `merged/` = full model loadable directly by vLLM/transformers; also the data manifest and the
  eval JSONs below).
- Data: `valentinsix/toolsel-data` `v1/` — 5,277 train examples, 196 tool families; teacher
  Qwen3.5-9B (examples) + Qwen3-235B-A22B (tools, blind-solve verification). BFCL decontaminated.
- Training: Qwen3.5-0.8B, LoRA r16/α32 on all LM linear layers (10.2M trainable params), 3 epochs,
  lr 2e-4, effective batch 32, completion-only loss. 2h12m on one 24GB MIG slice, peak 12.1GB.
  Eval loss per epoch: 0.0042 → 0.0038 → 0.0042 (slight overfit in epoch 3).

Internal val (329 examples, 13 tool families never seen in training; greedy decoding):

| Model | Parsed | Correct tool | Exact (tool + args) |
|---|---|---|---|
| Qwen3.5-0.8B base | 93.6% | 87.8% | 54.4% |
| v1-r16-e3 | 100% | 100% | 95.7% |

Exact match by distractor type — base → fine-tuned: hard 49.7 → 94.7, mixed 56.0 → 95.2,
random 63.2 → 98.7.
Base errors are mostly extra (unrequested) arguments (100/329), then malformed output (21) and
wrong tool (15). Fine-tuned errors: missing args 6, wrong values 5, extra args 3.

This is in-distribution with respect to the data generator; BFCL below is the real test.
Files: `results/v1val_*.json`.

### BFCL (held out) — `toolsel/eval_bfcl.py`, official AST checker

Same prompt as training (chat template, thinking off), greedy decoding, BFCL v4 data
(pinned commit). Accuracy = official BFCL AST accuracy; *tool* = exactly one call naming the
ground-truth function; *args|tool* = accuracy among examples whose tool is right. Base models
of other sizes are untrained references (9B run in FP8 to fit the 24GB slice).

| Model | Multiple (200) | Live Multiple (1053) | Mean | Tool sel. M / LM | Args\|tool M / LM |
|---|---|---|---|---|---|
| Qwen3.5-0.8B base | 66.5 | 54.1 | 60.3 | 75.0 / 78.5 | 88.7 / 68.9 |
| **Qwen3.5-0.8B v1-r16-e3** | **92.0** | **69.7** | **80.9** | **100 / 95.4** | 92.0 / 73.0 |
| Qwen3.5-2B base | 88.5 | 72.7 | 80.6 | 95.0 / 93.3 | 93.2 / 77.9 |
| Qwen3.5-4B base | 93.5 | 78.9 | 86.2 | 98.0 / 93.9 | 95.4 / 84.0 |
| Qwen3.5-9B base (FP8) | 94.5 | 79.7 | 87.1 | 99.0 / 95.4 | 95.5 / 83.6 |

- Fine-tuning: +25.5 (Multiple) / +15.6 (Live) points; the 0.8B now matches the 2B on the mean
  and its tool selection equals the 9B's. Per example: 301 fixed, 86 broken.
- Base 0.8B errors (Multiple + Live): no_call 166 (answers in prose), wrong_values 263,
  wrong_tool 87, multiple_calls 16. After fine-tuning: no_call 0, wrong_tool 45,
  wrong_values 267.
- Remaining gap is argument values on Live Multiple (252 of 319 errors): mostly string
  conventions the real API expects — `"New York, NY"` vs `"New York"`, `"2019"` for "'19",
  dates, defaults such as `track="any"`, fixing typos — and 23 cases where BFCL requires an
  optional argument. Our v1 data told the teacher to copy string values verbatim from the query,
  which teaches the opposite. Main data fix for v2: include examples where the description fixes a
  value format and the value must be normalized / inferred.
- Files: `results/bfcl_*.json` (per-example outputs, error labels and checker messages).
