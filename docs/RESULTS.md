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

### BFCL transfer categories (not decontaminated against our data)

`python -m toolsel.eval_bfcl --categories transfer`. Irrelevance = correct iff no call;
live_relevance = correct iff a call is made.

| Category (n) | 0.8B base | v1-r16-e3 | **v12-r16-e2** | 2B | 4B | 9B FP8 |
|---|---|---|---|---|---|---|
| simple_python (400) | 72.8 | 84.3 | **86.5** | 77.5 | 91.5 | 94.5 |
| live_simple (258) | 56.6 | 76.4 | 72.1 | 71.7 | 80.2 | 83.3 |
| parallel (200) | 45.0 | 48.5 | **79.5** | 50.5 | 79.5 | 84.5 |
| parallel_multiple (200) | 54.0 | 69.0 | **82.0** | 72.0 | 86.5 | 89.0 |
| live_parallel (16) | 62.5 | 31.3 | **75.0** | 62.5 | 56.3 | 87.5 |
| live_parallel_multiple (24) | 50.0 | 50.0 | **75.0** | 45.8 | 83.3 | 79.2 |
| irrelevance (240) | 69.2 | 0.8 | **85.0** | 60.0 | 91.7 | 84.2 |
| live_irrelevance (884) | 75.8 | 1.1 | 70.7 | 60.4 | 77.5 | 76.0 |
| live_relevance (16) | 56.3 | 100 | 81.3 | 87.5 | 75.0 | 81.3 |

v1 (single-call only, always a call) made the model call a tool for everything (irrelevance
0.8%) and emit one call for parallel requests (85 wrong_call_count). Files: `results/bfclx_*.json`.

## Efficiency — `toolsel/bench_efficiency.py`

BFCL Live Multiple prompts (mean 1,089 prompt tokens), one MIG 1g.24gb slice of an RTX PRO 6000.
Latency = one request at a time (greedy, after warmup); throughput = all 1,053 prompts at once
(vLLM); memory = peak with plain transformers bf16, one request at a time.

| Model | p50 / p90 latency (s) | Requests/s | Weights / peak GB |
|---|---|---|---|
| **0.8B v1-r16-e3** | **0.25 / 0.45** | **36.0** | **1.59 / 2.28** |
| 0.8B base | 0.31 / 0.54 | 34.1 | 1.59 / 2.28 |
| 2B base | 0.60 / 1.00 | 20.6 | 4.12 / 4.84 |
| 4B base | 1.44 / 2.48 | 7.35 | 8.46 / 9.91 |
| 9B base (vLLM FP8; memory bf16) | 1.36 / 2.33 | 8.32 | 17.53 / 19.02 |

The fine-tuned model is slightly faster than base because its answers are shorter (54 vs 65
output tokens). v12 has the same architecture and size. Files: `results/eff_*.json`.

## Ablations on v1 (BFCL Multiple / Live Multiple / mean; internal = v1 val exact)

| Run | Train ex. | Epochs | BFCL | LM tool | Internal | Train min |
|---|---|---|---|---|---|---|
| v1-n1000-e3 | 1,000 | 3 | 91.0 / 69.4 / 80.2 | 96.2 | 90.6 | 25 |
| v1-n2500-e3 | 2,500 | 3 | 90.5 / 72.4 / 81.4 | 95.9 | 93.6 | 63 |
| v1-r16-e3 | 5,277 | 3 | 92.0 / 69.7 / 80.9 | 95.4 | 95.7 | 131 |
| **v1-r16-e2** | 5,277 | **2** | **92.5 / 72.2 / 82.3** | 95.5 | 96.4 | 88 |
| v1orig-r16-e3 | 4,607 | 3 | 93.0 / 72.1 / 82.5 | 96.1 | 96.1 | 115 |
| v1hard-r16-e3 | 4,607 | 3 | 90.5 / 74.4 / 82.4 | 96.7 | 96.7 | 113 |
| v1random-r16-e3 | 4,607 | 3 | 92.5 / 71.8 / 82.2 | 95.8 | 97.0 | 117 |

- **Data size:** BFCL saturates by ~1K examples (80.2); more data helps in-distribution
  (90.6 → 95.7) but BFCL's remaining errors are value conventions, not tool choice.
- **Epochs:** 2 ≥ 3 (82.3 vs 80.9) at 2/3 the cost → v2 uses 2 epochs.
- **Distractors:** `toolsel/data/resample.py` redraws distractors for the same queries —
  `hard` = all same-domain, `random` = all random, `orig` = v1's mix — re-verifies with the 9B
  teacher and keeps the 4,607 examples that pass under all three. Means are within 0.3 points;
  hard distractors give the best Live Multiple (+2.3) and tool selection but −2.5 on Multiple
  (200 examples). Null result at this scale: tool selection is already ~96%. The verifier also
  rejected hard and random nearly equally (4,739 vs 4,749 kept). Data: HF `ablation/v1_*`.

## v12-r16-e2 — v1 + v2 data (Phase 2)

v2 data (`configs/data_v2.yaml`, $1.83 API incl. smoke test): 205 new tool families (889 functions, no overlap with
v1 tool names); 16,000 generated → 8,855 verified (single 5,276 / parallel 1,392 / none 2,187)
→ 7,635 train / 536 val after BFCL decontamination (all categories) and family hold-out. Kinds:
*single* with 70% "normalize" values (the description fixes a format, the value must be
converted), *parallel* (same function N times or different functions), *none* (no tool fits →
text reply; related / unrelated / chit-chat). Trained on v1 + v2 (12,912 examples), 2 epochs,
3h37m.

| Model | BFCL M / LM / mean | LM tool | v1 val | v2 val (single / parallel / none) |
|---|---|---|---|---|
| v1-r16-e3 | 92.0 / 69.7 / 80.9 | 95.4 | 95.7 | 62.7 (91.0 / 46.7 / 0.0) |
| v1-r16-e2 | 92.5 / 72.2 / 82.3 | 95.5 | 96.4 | — |
| **v12-r16-e2** | 90.5 / 71.0 / 80.8 | 93.2 | **97.3** | **93.8 (93.5 / 86.7 / 100)** |

- Fixes the v1 failure modes: irrelevance 0.8 → 85.0, parallel 48.5 → 79.5, parallel_multiple
  69.0 → 82.0 (the 0.8B now matches the 4B on parallel and beats the 2B on everything but
  live_simple / live_relevance).
- Costs ~1.5 points on BFCL main: it now sometimes abstains (18 no_call on Live Multiple) or
  makes several calls (20 multiple_calls), and Live Multiple tool selection drops 95.4 → 93.2.
  wrong_values on Live Multiple fell 252 → 214, so the normalize data helped a bit.
- Overall the best general model; v1-r16-e2 remains best on Multiple / Live Multiple alone.
- HF: `valentinsix/toolsel-qwen3.5-0.8b/v12-r16-e2` (merged + adapter), data `toolsel-data/v2`.

## v2-r16-e2 — v2-only comparison (Phase 2 follow-up)

Trained on the 7,635 v2 examples only for 2 epochs (LoRA r=16). Training took 2h07m on one
RTX PRO 6000, with 12.57 GB peak allocated GPU memory. Final train loss was 0.1708 and loss on a
200-example validation sample was 0.1442. The merged checkpoint is currently local at
`/scratch/$USER/cs6501/checkpoints/v2-r16-e2/`.

| Model | BFCL Multiple | Live Multiple | Mean | Live Multiple tool |
|---|---:|---:|---:|---:|
| v1-r16-e2 | 92.5 | 72.2 | **82.3** | **95.5** |
| v12-r16-e2 | 90.5 | 71.0 | 80.8 | 93.2 |
| **v2-r16-e2** | 89.5 | 69.7 | 79.6 | 92.6 |

V2-only improves substantially over the 0.8B base (60.3 mean), but trails v1-only by 2.7 points
and v1+v2 by 1.2 points. Its main remaining failure is argument values (224 errors on Live
Multiple), while tool choice remains strong. This suggests v2 adds useful normalization,
parallel-call, and abstention behavior, but does not replace the basic single-call coverage in v1.
File: `results/bfcl_v2-r16-e2.json` (1,253 predictions).

## Seeds, LoRA settings, and v2 mix fixes (Phase 2)

Same eval as above. Mean = (Multiple + Live Multiple) / 2. `train.py --set seed=N` etc.

| Run | Change | BFCL M / LM / mean | LM tool | v1 val |
|---|---|---|---|---|
| v1-r16-e2 | seed 0 | 92.5 / 72.2 / 82.3 | 95.5 | 96.4 |
| v1-r16-e2-s1 | seed 1 | 93.5 / 73.8 / 83.6 | 96.1 | 96.0 |
| v1-r16-e2-s2 | seed 2 | 91.0 / 70.7 / 80.8 | 96.2 | 96.4 |
| **v1 3 seeds** | | **92.3 / 72.2 / 82.2 ± 1.4** | 95.9 | 96.3 |
| v1-r32-e2 | rank 32 | 92.5 / 69.1 / 80.8 | 95.7 | 96.0 |
| v1-r64-e2 | rank 64 | 88.0 / 67.4 / 77.7 | 95.7 | 96.0 |
| v1-r16-e2-lr1e4 | lr 1e-4 (vs 2e-4) | **93.0 / 74.9 / 84.0** | 96.1 | 95.1 |

| Run (v1 + v2 data) | Change | BFCL M / LM / mean | LM tool | Irrel. | Parallel | v2 val |
|---|---|---|---|---|---|---|
| v12-r16-e2 | seed 0 | 90.5 / 71.0 / 80.8 | 93.2 | 85.0 | 79.5 | 93.8 |
| v12-r16-e2-s1 | seed 1 | 91.5 / 70.9 / 81.2 | 93.7 | 80.4 | 77.5 | 92.7 |
| v12-r16-e2-s2 | seed 2 | 90.0 / 71.5 / 80.8 | 93.7 | 80.4 | 79.0 | 93.5 |
| **v12 3 seeds** | | **90.7 / 71.1 / 80.9 ± 0.2** | 93.5 | 81.9 | 78.7 | 93.3 |
| v12half-r16-e2 | half the no-tool examples | 91.0 / 71.2 / 81.1 | 93.7 | 82.5 | 77.0 | 92.2 |
| v1x2v2-r16-e2 | v1 data twice | 90.0 / 71.9 / 80.9 | 93.9 | 82.9 | 79.0 | 93.3 |

(± = sample std over seeds.)
- **Seed noise is ~±1.4 points on the v1 BFCL mean.** So e2 vs e3 (82.3 vs 80.9) and the distractor
  ablation (0.3-point spread) are within noise; the +22 gain over base (60.3) is far outside it.
- **LoRA rank:** 16 is enough; 32 is no better and 64 is worse (77.7, below every seed).
- **Learning rate 1e-4** gives the best single run (84.0), just above the seed range; one seed only.
- **v1 + v2 costs ~1.3 points on BFCL main** (80.9 ± 0.2 vs 82.2 ± 1.4), consistently over seeds, in
  exchange for irrelevance ~1 → ~82 and parallel ~49 → ~79. The cost is tool selection on Live
  Multiple (95.9 → 93.5), not values. Neither halving the no-tool data nor doubling v1 recovers it,
  so it is not just the mix ratio.
