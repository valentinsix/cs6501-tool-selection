# Tool selection with sub-billion-parameter LMs (CS6501)

Specializing Qwen3.5-0.8B for BFCL Multiple / Live Multiple via LoRA SFT on synthetic data from an
open-weight teacher (Qwen3.5-9B, vLLM). Proposal: `main.tex`; task split: `todo.md`;
prompt/data format shared by training and evaluation: [`docs/FORMAT.md`](docs/FORMAT.md).

## Layout
```
toolsel/format.py        prompt rendering + output parsing (shared with eval)
toolsel/schema.py        BFCL-style tool schema / call validation
toolsel/data/pipeline.py synthetic data: tools -> examples -> verify -> build
toolsel/train.py         LoRA SFT
toolsel/eval_internal.py eval on our held-out synthetic val
toolsel/eval_bfcl.py     BFCL Multiple / Live Multiple, official AST checker
configs/                 data and training configs
slurm/                   job scripts (account neuralnets, gpu-mig; never a specific GPU type)
scripts/get_bfcl.sh      fetch pinned BFCL eval files (eval + decontamination only)
```

## Cluster (UVA Rivanna)
```bash
rsync -a --exclude data/gen ./ rivanna:cs6501/   # sync code (incl. .git) from your laptop
ssh rivanna && cd ~/cs6501
./scripts/get_bfcl.sh
sbatch slurm/gen_data.sbatch configs/data_v1.yaml                 # full v1 data
sbatch slurm/gen_data.sbatch configs/data_v1.yaml --n-examples 300 --out-dir data/gen/smoke
sbatch slurm/train.sbatch configs/train_lora.yaml --run-name v1-r16
sbatch slurm/eval_bfcl.sbatch --model /scratch/jes8ft/cs6501/checkpoints/v1-r16/merged --out results/bfcl_v1-r16.json
```
Environment: `~/envs/toolsel` (vllm, transformers, peft); HF cache in `/scratch/jes8ft/hf_cache`.
BFCL checker (only the AST checker is used, so its many API-client deps are skipped):
`pip install --no-deps bfcl-eval==2026.3.23 && pip install tree_sitter==0.21.3 tree-sitter-java==0.21.0 tree-sitter-javascript==0.21.4`

## Tests
`python -m pytest tests` (format round-trip over all BFCL Multiple/Live Multiple answers, and an
offline pipeline test with a fake teacher).
