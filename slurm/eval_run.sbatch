#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 02:00:00
#SBATCH -J toolsel-evalrun
#SBATCH -o logs/%x-%j.out
# usage: sbatch -d afterok:<train job> slurm/eval_run.sbatch RUN_NAME
# internal val + BFCL Multiple / Live Multiple for a finished training run's merged model
source slurm/env.sh
RUN=$1
M=/scratch/jes8ft/cs6501/checkpoints/$RUN/merged
python -m toolsel.eval_internal --model "$M" --data data/gen/v1/val.jsonl --out "results/v1val_$RUN.json"
python -m toolsel.eval_bfcl --model "$M" --out "results/bfcl_$RUN.json"
