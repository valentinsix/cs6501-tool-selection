#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 02:00:00
#SBATCH -J toolsel-bfcl
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/eval_bfcl.sbatch --model M [--out results.json]
source slurm/env.sh
"$HOME/envs/toolsel/bin/python" -m toolsel.eval_bfcl "$@"
