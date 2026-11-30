
# Project Task Distribution

## Phase 1 — Before Checkpoint (8–10 Days)

### Person A — Data Generation & Training

- [x] Set up Qwen3.5-0.8B and LoRA fine-tuning infrastructure.
- [x] Define a shared input/output format with Person B.
- [x] Implement synthetic data generation using a stronger teacher model.
- [x] Generate and validate an initial dataset (~1K–5K examples).
- [x] Run a small SFT smoke test (~100–200 examples).
- [x] Train the first specialized model using LoRA.
- [x] Share the trained checkpoint and training statistics with Person B.

### Person B — Evaluation & Analysis

- [x] Set up the BFCL evaluation pipeline (Multiple Function and Live Multiple).
- [x] Evaluate the pretrained Qwen3.5-0.8B baseline.
- [x] Implement separate metrics for tool selection, argument correctness, and end-to-end accuracy.
- [x] Analyze baseline errors (wrong tool, wrong arguments, malformed outputs).
- [x] Prepare the evaluation pipeline to load Person A's LoRA checkpoints.
- [x] Evaluate the first fine-tuned checkpoint as soon as it is available.
- [x] Compare pretrained vs. specialized performance and prepare preliminary results.

### Joint Tasks

- [x] Agree on the evaluation protocol and data format on Day 1. (`docs/FORMAT.md`)
- [x] Integrate the training and evaluation pipelines early. (`slurm/eval_run.sbatch` chained after training)
- [ ] Prepare checkpoint slides presenting the methodology, preliminary results, and next steps.

---

## Phase 2 — After Checkpoint

### Person A — Training & Data Experiments

- [ ] Expand the synthetic dataset to ~20K examples. — partial: v1 + v2 = 12.9K train (v2: parallel, no-tool, normalized values)
- [ ] Run data-efficiency experiments (1K, 5K, 20K). — partial: 1K / 2.5K / 5.3K done (BFCL flat ~80–81); 20K needs more data
- [x] Compare training with random vs. semantically similar distractors. (null result, within 0.3 pts)
- [x] Improve synthetic data quality and filtering. (v2 data, multiset verification, BFCL decontam on all categories)
- [x] Tune LoRA hyperparameters if necessary. (epochs, rank 16/32/64, lr 2e-4/1e-4)
- [x] Run multiple seeds for the main experiments. (3 seeds for v1 and v1 + v2)
- [ ] Optionally explore full fine-tuning or more advanced post-training methods.

### Person B — Evaluation & Generalization

- [x] Evaluate all trained checkpoints on held-out BFCL subsets.
- [x] Benchmark selected larger general-purpose models. (Qwen3.5 2B / 4B / 9B)
- [ ] Conduct detailed error analysis across models. — partial: error categories per model in `results/`, written up for 0.8B base / v1 / v12
- [ ] Evaluate robustness to semantically similar distractors. — partial: internal val split by distractor type (hard / mixed / random)
- [x] Test generalization to unseen tools and function descriptions. (family-held-out val; BFCL tools decontaminated from training)
- [x] Measure inference latency, throughput, and peak GPU memory.
- [ ] Analyze accuracy–efficiency trade-offs. — numbers in `docs/RESULTS.md`; plot / write-up pending
- [x] Optionally evaluate transfer to other BFCL categories.

### Joint Tasks

- [ ] Interpret experimental results and identify remaining weaknesses.
- [ ] Decide which additional experiments are most informative.
- [ ] Prepare final plots, tables, and presentation/report.

---

## Phase 3 — Final presentation (Dec 2)

Results due Dec 1 morning; Dec 1 = slides only. Runs on Rivanna (`gpu-mig`).

### Runs (launch Nov 29)

- [ ] lr 1e-4 seeds: v1 s1, s2 (s0 = `v1-r16-e2-lr1e4`, 84.0) — does lr 1e-4 hold up?
      (Valentin, submitted Nov 29.) The v1+v2 side is covered by Michael's sweep: V1/V2 mixtures
      (10 / 25 / 50% / normalize-only), then lr 1e-4 x 3 seeds on the best mixture
      (`configs/mixes/LOW_LR_SWEEP.md`), plus xLAM public-data runs (`configs/xlam/`).
- [ ] BFCL transfer categories for `v1-r16-e2` (checkpoint headline model) and the lr winner.
- [ ] Distractor robustness on BFCL: add K = 0 / 4 / 8 / 16 extra tools (similar vs random) to
      Multiple / Live Multiple; base 0.8B, ours, 2B, 4B, 9B (`toolsel/eval_robust.py`).
- [ ] Cascade router: re-eval ours with tool-choice log-probs (`eval_bfcl --logprobs`); offline
      curve of accuracy and mean latency vs fraction deferred to the 9B (`scripts/cascade.py`).

### Analysis (Nov 30, CPU)

- [ ] Error analysis across all models (incl. 2B / 4B / 9B) with `scripts/analyze_errors.py`.
- [ ] Regenerate plots; update `docs/RESULTS.md` and `docs/PROGRESS.md`.

### Dropped (future work)

- Data v3 (argument-value targeted) + 20K data-size point — too risky for the deadline; the
  1K / 2.5K / 5.3K curve already shows BFCL is flat past 1K.
- Full fine-tuning; comparison with xLAM / Hammer small function-calling models.
