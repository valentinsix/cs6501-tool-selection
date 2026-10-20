#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 02:00:00
#SBATCH -J toolsel-eff
#SBATCH -o logs/%x-%j.out
# usage: sbatch slurm/bench_efficiency.sbatch NAME MODEL [extra vLLM-mode args, e.g. --quantization fp8]
source slurm/env.sh
NAME=$1; MODEL=$2; shift 2
python -m toolsel.bench_efficiency --mode vllm --model "$MODEL" --out "results/eff_vllm_$NAME.json" "$@"
python -m toolsel.bench_efficiency --mode hf --model "$MODEL" --out "results/eff_hf_$NAME.json"
