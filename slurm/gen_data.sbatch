#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G         # gpu-mig QOS max: 2 cpu, 30G, 1 gpu
#SBATCH -t 24:00:00
#SBATCH -J toolsel-gen
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/gen_data.sbatch configs/data_v1.yaml [--n-examples N --out-dir DIR --stage S]
source slurm/env.sh
python -m toolsel.data.pipeline --config "$@"
