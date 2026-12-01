#!/bin/bash
#SBATCH -A neuralnets
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=30G
#SBATCH -t 03:00:00
#SBATCH -J toolsel-demo
#SBATCH -o logs/%x-%j.out
# Streamlit benchmark app (demo/live_agent_app.py) on a GPU node, bound to the node's localhost only.
# usage: sbatch slurm/demo_app.sbatch [PORT]; then from the laptop (node name in squeue):
#   ssh -J rivanna -L 8501:localhost:PORT $USER@NODE   and open http://localhost:8501
set -euo pipefail
source slurm/env.sh
PORT=${1:-8501}
export TOOLSEL_MODEL_PATH=${TOOLSEL_MODEL_PATH:-/scratch/$USER/cs6501/checkpoints/v12-r16-e2/merged}
export PYTHONNOUSERSITE=1
echo "node=$(hostname) port=$PORT model=$TOOLSEL_MODEL_PATH"
"$HOME/envs/toolsel/bin/python" -m streamlit run demo/live_agent_app.py \
  --server.address 127.0.0.1 --server.port "$PORT" --server.headless true \
  --browser.gatherUsageStats false
