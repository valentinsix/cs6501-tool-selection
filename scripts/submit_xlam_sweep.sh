#!/bin/bash
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
mkdir -p logs

ACCOUNT=${SLURM_ACCOUNT:-raiselab}
QOS=${SLURM_QOS:-normal}
TRAIN_PARTITION=${TRAIN_PARTITION:-gpu}
TRAIN_GRES=${TRAIN_GRES:-gpu:a6000:1}
TRAIN_TIME=${TRAIN_TIME:-08:00:00}
EVAL_PARTITION=${EVAL_PARTITION:-gpu-mig}
EVAL_GRES=${EVAL_GRES:-gpu:1}
EVAL_TIME=${EVAL_TIME:-03:00:00}

for required in data/gen/xlam/train_5k.jsonl data/gen/xlam/train_10k.jsonl; do
  if [[ ! -s "$required" ]]; then
    echo "Missing $required; run scripts/prepare_xlam.py first." >&2
    exit 1
  fi
done

RUNS=(
  "xlam5k-r16-lr1e4-e2:configs/xlam/train_xlam_5k.yaml"
  "xlam10k-r16-lr1e4-e2:configs/xlam/train_xlam_10k.yaml"
  "v1xlam5k-r16-lr1e4-e2:configs/xlam/train_v1_xlam_5k.yaml"
  "v1xlam10k-r16-lr1e4-e2:configs/xlam/train_v1_xlam_10k.yaml"
)

for spec in "${RUNS[@]}"; do
  IFS=: read -r run config <<< "$spec"
  train_job=$(sbatch --parsable -A "$ACCOUNT" --qos="$QOS" \
    -p "$TRAIN_PARTITION" --gres="$TRAIN_GRES" -t "$TRAIN_TIME" \
    -J "train-$run" slurm/train.sbatch "$config" --run-name "$run")
  train_job=${train_job%%;*}
  eval_job=$(sbatch --parsable -A "$ACCOUNT" --qos="$QOS" \
    -p "$EVAL_PARTITION" --gres="$EVAL_GRES" -t "$EVAL_TIME" \
    -J "eval-$run" --dependency="afterok:$train_job" \
    slurm/eval_run.sbatch "$run" v2)
  eval_job=${eval_job%%;*}
  printf '%-30s train=%s eval=%s\n' "$run" "$train_job" "$eval_job"
done
