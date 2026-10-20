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

This is in-distribution with respect to the data generator; **BFCL Multiple / Live Multiple is the
real test** (Person B). Files: `results/v1val_*.json`.
