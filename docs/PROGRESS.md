# Progress log

What we ran, what worked, what failed and how it was fixed, and why we made each decision.
Numbers are in `docs/RESULTS.md`; task status is in `todo.md`. BFCL scores below are
Multiple / Live Multiple / mean, from the official AST checker.

## Setup (Oct 19)

- **Model:** Qwen3.5-0.8B with LoRA rank 16 on the language-model linear layers.
  - Qwen3.5 is hybrid: Gated DeltaNet layers plus full attention, and the LoRA targets cover both.
  - The vision tower is left untouched.
- **Cluster:** Rivanna `gpu-mig` partition, one 24 GB MIG slice per job, 2 CPUs, 30 GB RAM.
  - We never request a specific GPU type, because that costs the group extra.
  - A few jobs run at a time; the rest queue.
- **Shared format:** `docs/FORMAT.md`. Tools are passed through the Qwen chat template, thinking
  is off, and outputs are parsed back into BFCL's format. `tests/test_format.py` round-trips every
  BFCL ground-truth answer.
- **Storage:**
  - Data: private HF dataset `valentinsix/toolsel-data`.
  - Checkpoints: private HF model `valentinsix/toolsel-qwen3.5-0.8b`, one folder per run.

## Data v1 (Oct 19): 5,277 train / 329 val

Pipeline (`toolsel/data/pipeline.py`, `configs/data_v1.yaml`):

1. **Tool families:** Qwen3-235B via OpenRouter designs them. 936 functions, $0.16.
2. **Requests and answers:** a local Qwen3.5-9B teacher writes a request plus the correct call for
   9,000 examples. It runs in vLLM on one MIG slice and needs FP8 to fit.
3. **Blind check:** Qwen3-235B solves each request without seeing the answer, and we keep the
   example only if its call matches. 6,098 of 9,000 kept, $0.97. Most rejections (2,651) are
   argument mismatches.
4. **Build:**
   - remove anything overlapping BFCL (tool names, 8-grams, near-duplicates);
   - hold out whole tool families for validation.

   Result: 5,277 train / 329 val.

**Problems along the way:**

| Problem | Fix |
|---|---|
| The 9B teacher didn't fit a 24 GB slice in bf16 | Serve it in FP8 |
| The teacher ran out of state cache with too many parallel requests | Cap its concurrency |
| Strict decoding left artifacts in tool schemas | Clean them |
| Generated string values drifted from the request | Require values to be copied verbatim from the request |

The verbatim rule later turned out to hurt BFCL Live, which expects normalized values such as
"New York, NY". That is why v2 adds normalized values.

## Training and evaluating v1 (Oct 19–20)

- **Smoke test:** 165 examples, to check the pipeline end to end.
- **v1-r16-e3:** the first real model, 3 passes over the data, 2h12m.
  - **Failure:** out of memory at step 25 with batch 4. Qwen's 248K-word vocabulary makes the
    output layer huge (a 6 GB tensor).
  - **Fix:** batch 2 with gradient accumulation 16 (effective batch 32), plus
    `expandable_segments`. Peak memory is 12 GB.
- **Uploading to HF failed** with `LocalTokenNotFoundError`. `HF_HOME` is on scratch, but the
  login token lives in home. Fix: `HF_TOKEN_PATH` in `slurm/env.sh`.
- **BFCL evaluation** (`toolsel/eval_bfcl.py`):
  - `bfcl-eval` pulls in every API client when imported, so we stub its `model_config` module and
    install it with `--no-deps`.
  - **Result:** base 0.8B 60.3 → v1 80.9. That equals the 2B (80.6) and is below the 4B and 9B
    (86–87). Tool selection on Multiple is 100%.
  - Most remaining errors are argument values on Live Multiple: 252 of 319.

## Phase 2 experiments (Oct 20)

- **Transfer categories:**
  - **What broke:** v1 always calls a tool. Its "no relevant tool" score is 0.8% (base 69%).
  - It also makes one call where several are needed: Parallel 48.5.
  - **Cause:** v1 data had only single-call examples.
- **Speed and memory** (`toolsel/bench_efficiency.py`):

  | Model | Seconds per request | GB peak |
  |---|---|---|
  | Ours | 0.25 | 2.3 |
  | 9B (FP8) | 1.36 | 19 |
  | 4B | 1.44 | 9.9 |

- **Data size:** 1K examples already gives 80.2 on BFCL. More data helps only our own validation
  set (90.6 → 95.7).
- **Passes:** 2 passes gave 82.3 vs 80.9 for 3. That gap was later shown to be within seed noise,
  so we use 2 because it's cheaper.
- **Wrong options, same-family vs random** (`toolsel/data/resample.py`):
  - same 4,607 queries, distractors redrawn, re-checked;
  - no difference (82.2–82.5);
  - the checker also rejected both versions at about the same rate.

## Data v2 and the v1 + v2 model (Oct 20)

- **v2 data** (`configs/data_v2.yaml`): 205 new tool families with no names shared with v1.
  - **Example kinds:**
    - single calls, 70% of them needing value normalization;
    - several calls;
    - "no tool fits", answered in text.
  - **Pilot first:** 300 examples ($0.03). Only 24% of the several-call examples passed the check,
    because the generator made up IDs, so we raised their share before the full run.
  - **Full run:** 16,000 generated → 8,855 kept → 7,635 train / 536 val. $1.64 for the check
    plus $0.16 for the tool families.
- **Mistake:** a sed quoting bug left `configs/train_lora_v2.yaml` empty after the first submission.
  The jobs were cancelled before they started and resubmitted with a config written in Python.
- **v12-r16-e2** (v1 + v2, 2 passes, 3h37m):
  - "no relevant tool" 0.8 → 85.0;
  - Parallel 48.5 → 79.5;
  - but BFCL main 80.8, about 1–1.5 points below v1.
- **v2-r16-e2** (v2 only, 2 passes, 2h07m):
  - BFCL Multiple 89.5, Live Multiple 69.7, mean 79.6;
  - below v1-only (82.3) and v1 + v2 (80.8), showing that v2 complements rather than replaces v1.
- **Uploaded to HF:**
  - v2 data and the wrong-option data sets;
  - `v1-r16-e2` and `v12-r16-e2` with full weights;
  - the other experiment runs as LoRA files only.
- **Demo page** (`demo/`, `scripts/build_demo.py`):
  - replays the recorded BFCL outputs at each model's measured median speed; nothing runs live;
  - the professor recommended a demo over slides for the checkpoint.

## Seeds, LoRA settings, v2 mix fixes (Oct 21–22)

Nine runs, each scored automatically when training finished.

- **Failure:** the learning-rate run crashed after 25 seconds. `--set lr=1e-4` was parsed as text,
  because YAML 1.1 needs a dot to read it as a number. Fixed in `train.py` and resubmitted.
- **Seed noise:**
  - v1: 82.2 ± 1.4 over 3 seeds;
  - v1 + v2: 80.9 ± 0.2.

  The earlier differences between passes and between wrong-option types are within this noise.
  The +22 gain over base is not.
- **LoRA settings:**

  | Setting | BFCL mean |
  |---|---|
  | Rank 32 | 80.8 |
  | Rank 64 | 77.7 (worse) |
  | Half learning rate (1e-4) | 84.0, the best single run, one seed only |

- **Fixing the v1 + v2 loss on BFCL main:**
  - half the "no tool fits" examples: 81.1;
  - v1 data included twice: 80.9.

  Neither worked. The loss comes from tool selection on Live Multiple (95.9 → 93.5), not from the
  mix of example types.

## API budget

All generation and checking used OpenRouter, Qwen3-235B. The key is only on the cluster, in
`~/.openrouter_env`.

| Step | Cost |
|---|---|
| v1 tool families (+ an earlier attempt) | $0.50 |
| v1 check | $0.97 |
| v2 tool families + pilot | $0.19 |
| v2 check | $1.64 |
| **Total** | **≈ $3.30** |

About $9 of credit is left.

## Open questions and next steps

- Does the half learning rate (84.0) hold up over more seeds? Does it also help v1 + v2?
- Can the ~1.3-point loss from v1 + v2 be recovered without losing "no tool fits" and several-call
  accuracy?
- Argument values are still the largest error group (about 210 of the roughly 280 Live Multiple
  errors). Targeted data would cost about $2 and would also give the ~20K point for the data-size
  curve.
- Write-ups still pending:
  - error analysis across models;
  - accuracy vs efficiency;
  - final report and plots.
