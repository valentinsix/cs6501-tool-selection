#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G         # gpu-mig QOS max: 2 cpu, 30G, 1 gpu
#SBATCH -t 12:00:00
#SBATCH -J toolsel-train
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/train.sbatch configs/train_lora.yaml [--train F --max-train N --run-name R]
source slurm/env.sh
python -m toolsel.train --config "$@"
