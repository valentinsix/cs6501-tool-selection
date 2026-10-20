#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 04:00:00
#SBATCH -J toolsel-resample
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/resample.sbatch [--src data/gen/v1 --modes hard random]
source slurm/env.sh
python -m toolsel.data.resample "$@"
