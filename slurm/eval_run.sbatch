#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 03:00:00
#SBATCH -J toolsel-evalrun
#SBATCH -o logs/%x-%j.out
# usage: sbatch -d afterok:<train job> slurm/eval_run.sbatch RUN_NAME [v2]
# with v2: also v2 val and the BFCL transfer categories
# internal val + BFCL Multiple / Live Multiple for a finished training run's merged model
set -euo pipefail
source slurm/env.sh
RUN=$1
M=/scratch/$USER/cs6501/checkpoints/$RUN/merged
"$HOME/envs/toolsel/bin/python" -m toolsel.eval_internal --model "$M" --data data/gen/v1/val.jsonl --out "results/v1val_$RUN.json"
"$HOME/envs/toolsel/bin/python" -m toolsel.eval_bfcl --model "$M" --out "results/bfcl_$RUN.json"
if [ "$2" = v2 ]; then
  "$HOME/envs/toolsel/bin/python" -m toolsel.eval_internal --model "$M" --data data/gen/v2/val.jsonl --out "results/v2val_$RUN.json"
  "$HOME/envs/toolsel/bin/python" -m toolsel.eval_bfcl --model "$M" --categories transfer --out "results/bfclx_$RUN.json"
fi
