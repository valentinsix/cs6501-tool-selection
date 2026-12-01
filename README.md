# Tool selection with sub-billion-parameter LMs (CS6501)

Specializing Qwen3.5-0.8B for BFCL Multiple / Live Multiple via LoRA SFT on synthetic data from an
open-weight teacher (Qwen3.5-9B, vLLM). Proposal: `main.tex`; task split: `todo.md`;
prompt/data format shared by training and evaluation: [`docs/FORMAT.md`](docs/FORMAT.md).

## Start here

Read in this order:
1. `docs/PROGRESS.md`: everything we ran, what failed and how it was fixed, decisions, API spend.
2. `docs/RESULTS.md`: all numbers (BFCL, transfer categories, efficiency, ablations, seeds).
3. `todo.md`: what is done and what is open (Person A = data and training, Person B = evaluation).
4. `docs/FORMAT.md`: the prompt and output format that training and evaluation share.

Benchmark website: `streamlit run demo/live_agent_app.py` (setup in
[`demo/LIVE_AGENT.md`](demo/LIVE_AGENT.md)). It runs the 0.8B fine-tune over held-out application
questions, optionally compares the same questions with OpenRouter, and shows selectable recorded
Qwen3.5 2B/4B/9B BFCL and efficiency baselines. It can also load those larger Qwen models
sequentially and benchmark them live on the same application questions. For the static
recorded-output presentation, open `demo/toolsel-demo.html` in a browser (see `demo/README.md`).

**Access you need** (ask the repo owner):
- GitHub: collaborator on `valentinsix/cs6501-tool-selection`.
- Hugging Face: read access to the two private repos below, then `huggingface-cli login`.
- Rivanna: your own account on allocation `neuralnets`. Scripts use `$USER` paths, so they work
  as is. Never request a specific GPU type in a job; it costs the group extra.
- OpenRouter key: only needed to generate new data or enable demo fallback. It lives in
  `~/.openrouter_env` on the
  account that runs generation and is never committed.

**Set up on Rivanna:**
```bash
git clone git@github.com:valentinsix/cs6501-tool-selection.git ~/cs6501 && cd ~/cs6501
module load miniforge/24.11.3-py3.12
conda create -y -p ~/envs/toolsel python=3.12 && source activate ~/envs/toolsel
pip install vllm==0.32.0 transformers==5.19.0 peft==0.21.2 accelerate==1.15.0 pyyaml jinja2 openai huggingface_hub pytest
pip install --no-deps bfcl-eval==2026.3.23 && pip install tree_sitter==0.21.3 tree-sitter-java==0.21.0 tree-sitter-javascript==0.21.4
huggingface-cli login                       # token goes to ~/.cache/huggingface/token
./scripts/get_bfcl.sh                       # BFCL eval files (pinned commit)
```
Versions we used: Python 3.12.15, vllm 0.32.0 (brings torch 2.13.0), transformers 5.19.0, peft 0.21.2.

## Data and models on Hugging Face

Data: private dataset [`valentinsix/toolsel-data`](https://huggingface.co/datasets/valentinsix/toolsel-data).

| Folder | Contents |
|---|---|
| `v1/` | 5,277 train / 329 val, single calls, val tool families held out; plus tools, rejects, stats |
| `v2/` | 7,635 train / 536 val: single (normalized values), several calls, "no tool fits" |
| `ablation/v1_orig`, `v1_hard`, `v1_random` | the same 4,607 v1 queries with different distractors |

Models: private model repo [`valentinsix/toolsel-qwen3.5-0.8b`](https://huggingface.co/valentinsix/toolsel-qwen3.5-0.8b),
one folder per training run. Each has `adapter/` (LoRA), `config.json`, `train_log.csv`,
`train_metrics.json` and `data_manifest.json`; some also have `merged/` (full weights, ready for vLLM).

| Run | Data | merged/ | Note |
|---|---|---|---|
| `v1-r16-e3` | v1, 3 epochs | yes | first model |
| `v1-r16-e2` | v1, 2 epochs | yes | best v1-only model on BFCL main |
| `v12-r16-e2` | v1 + v2, 2 epochs | yes | best all-round (declines, several calls) |
| `v2-r16-e2` | v2 only, 2 epochs | local only | isolates the contribution of v2 data |
| `v1-n1000-e3`, `v1-n2500-e3` | 1K / 2.5K of v1 | no | data-size curve |
| `v1orig-r16-e3`, `v1hard-r16-e3`, `v1random-r16-e3` | `ablation/` sets | no | distractor ablation |
| `v1-r16-e2-s1`, `v1-r16-e2-s2` | v1 | no | seeds |
| `v12-r16-e2-s1`, `v12-r16-e2-s2` | v1 + v2 | no | seeds |
| `v1-r32-e2`, `v1-r64-e2`, `v1-r16-e2-lr1e4` | v1 | no | LoRA rank, learning rate |
| `v12half-r16-e2`, `v1x2v2-r16-e2` | v1 + v2 variants | no | v2 mix fixes |

Download and evaluate:
```bash
huggingface-cli download valentinsix/toolsel-data --repo-type dataset --include "v1/*" "v2/*" --local-dir data/gen
huggingface-cli download valentinsix/toolsel-qwen3.5-0.8b --include "v12-r16-e2/merged/*" --local-dir checkpoints
python -m toolsel.eval_bfcl --model checkpoints/v12-r16-e2/merged --out results/bfcl_v12-r16-e2.json
# runs without merged/: download <run>/adapter/* and merge first
python scripts/merge_adapter.py checkpoints/v1-r32-e2/adapter checkpoints/v1-r32-e2/merged
```
Recorded outputs and scores of every run are already in `results/` (no GPU needed to analyse them).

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
scripts/push_checkpoint.py / merge_adapter.py   upload a run to HF / merge a LoRA adapter
scripts/build_demo.py    rebuild demo/toolsel-demo.html from results/
demo/live_agent_app.py   benchmark website: sequential local models + optional cloud + BFCL results
toolsel/demo_benchmark.py  capped local-vs-cloud accuracy, latency, and API-cost comparison
```

## Cluster (UVA Rivanna)
```bash
rsync -a --exclude data/gen ./ rivanna:cs6501/   # sync code (incl. .git) from your laptop
ssh rivanna && cd ~/cs6501
./scripts/get_bfcl.sh
sbatch slurm/gen_data.sbatch configs/data_v1.yaml                 # full v1 data
sbatch slurm/gen_data.sbatch configs/data_v1.yaml --n-examples 300 --out-dir data/gen/smoke
sbatch slurm/train.sbatch configs/train_lora.yaml --run-name v1-r16
sbatch slurm/eval_bfcl.sbatch --model /scratch/$USER/cs6501/checkpoints/v1-r16/merged --out results/bfcl_v1-r16.json
```
Environment: `~/envs/toolsel` (vllm, transformers, peft); HF cache in `/scratch/$USER/hf_cache`.
BFCL checker (only the AST checker is used, so its many API-client deps are skipped):
`pip install --no-deps bfcl-eval==2026.3.23 && pip install tree_sitter==0.21.3 tree-sitter-java==0.21.0 tree-sitter-javascript==0.21.4`

## Tests
`python -m pytest tests` (format round-trip over all BFCL Multiple/Live Multiple answers, and an
offline pipeline test with a fake teacher).
