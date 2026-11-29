#!/bin/bash
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
mkdir -p logs

ACCOUNT=${SLURM_ACCOUNT:-raiselab}
QOS=${SLURM_QOS:-normal}
PYTHON_BIN=${PYTHON_BIN:-$HOME/envs/toolsel/bin/python}

"$PYTHON_BIN" scripts/build_v2_mixes.py

RUNS=(
  "v1v2p10-r16-e2:configs/mixes/train_v1_v2_10pct.yaml"
  "v1v2p25-r16-e2:configs/mixes/train_v1_v2_25pct.yaml"
  "v1v2p50-r16-e2:configs/mixes/train_v1_v2_50pct.yaml"
  "v1v2norm-r16-e2:configs/mixes/train_v1_v2_normalize.yaml"
)

for spec in "${RUNS[@]}"; do
  IFS=: read -r run config <<< "$spec"
  train_job=$(sbatch --parsable -A "$ACCOUNT" --qos="$QOS" \
    slurm/train.sbatch "$config" --run-name "$run")
  train_job=${train_job%%;*}
  eval_job=$(sbatch --parsable -A "$ACCOUNT" --qos="$QOS" \
    --dependency="afterok:$train_job" slurm/eval_run.sbatch "$run" v2)
  eval_job=${eval_job%%;*}
  printf '%-22s train=%s eval=%s\n' "$run" "$train_job" "$eval_job"
done
