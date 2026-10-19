#!/usr/bin/env bash
# Fetch the BFCL v4 Multiple / Live Multiple eval files (questions + possible answers)
# into data/bfcl. Used only for evaluation and for decontaminating training data.
set -euo pipefail
REV=${BFCL_REV:-6ea57973c7a6097fd7c5915698c54c17c5b1b6c8}  # pinned gorilla commit
BASE=https://raw.githubusercontent.com/ShishirPatil/gorilla/$REV/berkeley-function-call-leaderboard/bfcl_eval/data
OUT=${1:-data/bfcl}
mkdir -p "$OUT/possible_answer"
for cat in multiple live_multiple; do
  curl -sfL "$BASE/BFCL_v4_$cat.json" -o "$OUT/BFCL_v4_$cat.json"
  curl -sfL "$BASE/possible_answer/BFCL_v4_$cat.json" -o "$OUT/possible_answer/BFCL_v4_$cat.json"
done
wc -l "$OUT"/BFCL_v4_*.json
