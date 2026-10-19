#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 02:00:00
#SBATCH -J toolsel-eval
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/eval_internal.sbatch --model M --data F [--out results.json]
source slurm/env.sh
python -m toolsel.eval_internal "$@"
