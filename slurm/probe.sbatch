#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 01:00:00
#SBATCH -J toolsel-probe
#SBATCH -o logs/%x-%j.out
source slurm/env.sh
python scripts/probe.py
