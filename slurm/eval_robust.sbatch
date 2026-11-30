#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 02:00:00
#SBATCH -J toolsel-robust
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/eval_robust.sbatch --model M --tag NAME [--quantization fp8]
# BFCL Multiple / Live Multiple with 4 / 8 / 16 extra similar or random tools (toolsel/eval_robust.py)
set -euo pipefail
source slurm/env.sh
"$HOME/envs/toolsel/bin/python" -m toolsel.eval_robust "$@"
