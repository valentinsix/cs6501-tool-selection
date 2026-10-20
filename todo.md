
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

- [ ] Agree on the evaluation protocol and data format on Day 1.
- [ ] Integrate the training and evaluation pipelines early.
- [ ] Prepare checkpoint slides presenting the methodology, preliminary results, and next steps.

---

## Phase 2 — After Checkpoint

### Person A — Training & Data Experiments

- [ ] Expand the synthetic dataset to ~20K examples.
- [ ] Run data-efficiency experiments (1K, 5K, 20K).
- [ ] Compare training with random vs. semantically similar distractors.
- [ ] Improve synthetic data quality and filtering.
- [ ] Tune LoRA hyperparameters if necessary.
- [ ] Run multiple seeds for the main experiments.
- [ ] Optionally explore full fine-tuning or more advanced post-training methods.

### Person B — Evaluation & Generalization

- [ ] Evaluate all trained checkpoints on held-out BFCL subsets.
- [ ] Benchmark selected larger general-purpose models.
- [ ] Conduct detailed error analysis across models.
- [ ] Evaluate robustness to semantically similar distractors.
- [ ] Test generalization to unseen tools and function descriptions.
- [ ] Measure inference latency, throughput, and peak GPU memory.
- [ ] Analyze accuracy–efficiency trade-offs.
- [ ] Optionally evaluate transfer to other BFCL categories.

### Joint Tasks

- [ ] Interpret experimental results and identify remaining weaknesses.
- [ ] Decide which additional experiments are most informative.
- [ ] Prepare final plots, tables, and presentation/report.
