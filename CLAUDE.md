# CS6501 tool-selection project

- Progress log (runs, failures, decisions, API spend): `docs/PROGRESS.md`; numbers: `docs/RESULTS.md`.
- Proposal `main.tex`, task split `todo.md` (user = Person A: data generation & training). Shared
  train/eval format: `docs/FORMAT.md` — any change to `toolsel/format.py` changes what the model
  sees at eval time; keep `tests/test_format.py` (BFCL round-trip) passing.
- Code is synced to the cluster with rsync (includes `.git`, so runs record the commit):
  `rsync -a --exclude data/gen ./ rivanna:cs6501/` — then `ssh rivanna 'cd ~/cs6501 && sbatch slurm/...'`.
  Generated data lives in `~/cs6501/data/gen/` on the cluster; checkpoints in
  `/scratch/jes8ft/cs6501/checkpoints/`, uploaded with `scripts/push_checkpoint.py` to the private
  HF repo `valentinsix/toolsel-qwen3.5-0.8b`. Datasets: private HF dataset `valentinsix/toolsel-data`
  (`v1/` = 5,277 train / 329 val, family-held-out; `v2/` = 7,635 train / 536 val with parallel,
  no-tool and normalized-value examples; `ablation/v1_{orig,hard,random}` = distractor ablation).
- Jobs: `slurm/*.sbatch` use `gpu-mig` (QOS: 2 cpus, 30G RAM, one 24GB MIG slice). Teacher
  Qwen3.5-9B must run in FP8 to fit.
- Local tests: `uv run --python 3.12 --with pytest --with transformers --with jinja2 --with pyyaml python -m pytest -q tests`
- Commit and push to `origin` (github.com/valentinsix/cs6501-tool-selection) after changes.
