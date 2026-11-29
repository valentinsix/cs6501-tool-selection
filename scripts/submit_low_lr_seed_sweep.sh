#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 {p10|p25|p50|norm}" >&2
  exit 2
fi

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
mkdir -p logs

case "$1" in
  p10)
    label=v1v2p10
    config=configs/mixes/train_v1_v2_10pct.yaml
    result=results/bfcl_v1v2p10-r16-e2.json
    ;;
  p25)
    label=v1v2p25
    config=configs/mixes/train_v1_v2_25pct.yaml
    result=results/bfcl_v1v2p25-r16-e2.json
    ;;
  p50)
    label=v1v2p50
    config=configs/mixes/train_v1_v2_50pct.yaml
    result=results/bfcl_v1v2p50-r16-e2.json
    ;;
  norm)
    label=v1v2norm
    config=configs/mixes/train_v1_v2_normalize.yaml
    result=results/bfcl_v1v2norm-r16-e2.json
    ;;
  *)
    echo "unknown mixture '$1'; use p10, p25, p50, or norm" >&2
    exit 2
    ;;
esac

if [ ! -f "$result" ]; then
  echo "Mixture evaluation is not finished: $result" >&2
  echo "Wait for the current sweep, compare its results, then rerun this command." >&2
  exit 1
fi

ACCOUNT=${SLURM_ACCOUNT:-raiselab}
QOS=${SLURM_QOS:-normal}
PARTITION=${SLURM_PARTITION:-gpu}
GRES=${SLURM_GRES:-gpu:a6000:1}

echo "mixture=$1 config=$config baseline_result=$result"
echo "training GPU request: partition=$PARTITION gres=$GRES"

for seed in 0 1 2; do
  run="${label}-r16-e2-lr1e4-s${seed}"
  train_job=$(sbatch --parsable -A "$ACCOUNT" --qos="$QOS" \
    -p "$PARTITION" --gres="$GRES" -t 04:00:00 \
    slurm/train.sbatch "$config" --run-name "$run" \
    --set lr=1.0e-4 --set seed="$seed")
  train_job=${train_job%%;*}
  eval_job=$(sbatch --parsable -A "$ACCOUNT" --qos="$QOS" \
    -p "$PARTITION" --gres="$GRES" -t 02:00:00 \
    --dependency="afterok:$train_job" slurm/eval_run.sbatch "$run" v2)
  eval_job=${eval_job%%;*}
  printf '%-32s train=%s eval=%s\n' "$run" "$train_job" "$eval_job"
done
